#!/usr/bin/env python
"""
inference_v2_testset.py — Multi-GPU V2 inference on misloc_pair_v3 test set.

Multi-GPU (torchrun task sharding):
    torchrun --nproc_per_node=N inference_v2_testset.py --config configs/v2_baseline_loc.yaml ...
Single GPU:
    python inference_v2_testset.py --config configs/v2_baseline_loc.yaml --gpus 0 ...

Key differences from V1 inference_testset.py:
  * No site_delta input (V2 model has no such input).
  * CFG via DiffusionSeqLoc.sample_given_nuclei(scale=...).
  * Multi-rank task sharding: tasks[rank::world_size].
  * Each rank writes its own subset; aggregate index_csv at the end (rank 0).

Outputs (under --out_dir, identical structure to V1):
  predictions/{sample_key}/{role}_nuc{NN}_pred.npy
  inference_index.csv
  esm_cache/  (shared across ranks, MD5-keyed)
"""

import argparse
import csv
import datetime
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# NCCL watchdog default 480s gets tripped when faster ranks wait on slower ones
# during long DDPM sampling loops. Disable strict heartbeat monitoring.
os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING",     "0")
os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "21600")
os.environ.setdefault("NCCL_TIMEOUT",                     "21600")
os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT",         "0")
os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING",        "1")

import numpy as np
import torch
import torch.distributed as dist
import yaml
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from seqloc.seqloc_conditioner import SeqLocConditioner, LOCATION_MAP, LOCATION_NAMES
from seqloc.diffusion_seqloc   import DiffusionSeqLoc

logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)


# ── DDP setup (inference: just for device placement & task sharding) ─────────

def setup_dist_inf():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank       = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl",
                                 timeout=datetime.timedelta(hours=6))
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def cleanup_dist():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ── ESM2 ─────────────────────────────────────────────────────────────────────

def _seq_hash(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]


class ESMEncoder:
    def __init__(self, esm_dir, cache_dir, device, max_length=1022):
        from transformers import AutoModel, AutoTokenizer
        log.info(f"Loading ESM2 from {esm_dir} ...")
        self.tok = AutoTokenizer.from_pretrained(str(esm_dir))
        self.esm = AutoModel.from_pretrained(str(esm_dir)).to(device).eval()
        for p in self.esm.parameters():
            p.requires_grad = False
        self.device = device
        self.max_length = max_length
        self.cache_dir = Path(cache_dir); self.cache_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def encode(self, seq):
        h = _seq_hash(seq)
        cache_f = self.cache_dir / f"{h}.npy"
        if cache_f.exists():
            return torch.from_numpy(np.load(str(cache_f))).to(self.device)
        enc = self.tok(seq, truncation=True, max_length=self.max_length,
                       padding=False, return_tensors="pt")
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        self.esm.eval()
        out = self.esm(input_ids=ids, attention_mask=mask)
        h_pool = (out.last_hidden_state * mask.unsqueeze(-1).float()).sum(1) \
                 / mask.sum(1).clamp(min=1e-8).unsqueeze(-1)
        h_pool = h_pool[0].cpu().numpy()
        np.save(str(cache_f), h_pool)
        return torch.from_numpy(h_pool).to(self.device)


# ── Diffusion loader ─────────────────────────────────────────────────────────

def load_pretrained_diffusion(ckpt_path, device):
    # release root (github_release/) holds the base model at src/model/diffusion.py;
    # this script lives at tasks/mutation_localization/diffusion/ -> 3 levels up.
    project_root = str(_HERE.parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    saved_src = {k: v for k, v in sys.modules.items()
                 if k == "src" or k.startswith("src.")}
    for k in list(saved_src):
        del sys.modules[k]
    try:
        from src.model.diffusion import get_diffusion_model
        diffusion = get_diffusion_model().to(device)
    finally:
        for k, v in saved_src.items():
            sys.modules.setdefault(k, v)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "models" in state:
        sd = state["models"]["diffusion"]
    else:
        sd = state.get("state_dict", state)
    sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
          for k, v in sd.items()}
    diffusion.load_state_dict(sd, strict=False)
    return diffusion


def load_v2_model(cfg, device):
    diffusion = load_pretrained_diffusion(cfg["pretrained_ckpt"], device)
    conditioner = SeqLocConditioner(
        seq_dim       = cfg.get("seq_dim", 1280),
        loc_emb_dim   = cfg.get("loc_emb_dim", 256),
        n_loc_classes = cfg.get("n_loc_classes", 8),
        dropout       = cfg.get("cond_dropout", 0.1),
    ).to(device)
    model = DiffusionSeqLoc(diffusion=diffusion, conditioner=conditioner,
                             class_drop_prob=0.0).to(device).eval()

    ckpt_dir = Path(cfg["output_dir"]) / "checkpoints"
    for phase in ("phase_b", "phase_a"):
        p = ckpt_dir / f"best_{phase}.pt"
        if p.exists():
            sd = torch.load(p, map_location=device, weights_only=False)
            conditioner.load_state_dict(sd["conditioner"])
            if "seq_cond_modules" in sd:
                model.diffusion.unet.seq_cond_modules.load_state_dict(sd["seq_cond_modules"])
            log.info(f"Loaded V2 ckpt from {p}")
            break
    return model


# ── Build tasks (same as V1, unchanged) ──────────────────────────────────────

def build_tasks(cascade_csv, pair_csv, manifest_csv, nuclei_root, num_nuclei=3):
    cascade = list(csv.DictReader(open(cascade_csv)))
    pairs   = {(r["gene"], r["variant"]): r
               for r in csv.DictReader(open(pair_csv))
               if r.get("pair_type", "") == "ref_mut"}
    manifest = list(csv.DictReader(open(manifest_csv)))
    by_key = {}
    for m in manifest:
        by_key.setdefault(m["sample_key"], []).append(m)

    tasks = []; seen_wt = set(); skipped = []
    nuclei_root = Path(nuclei_root)
    for r in cascade:
        gene = r["gene"]; variant = r["variant"]
        wt_loc_name = r["wt_loc_name"]
        smart_pred  = r["smart_final_mut_loc_name"]
        gt_mut_loc  = r["gt_mut_loc_name"]

        pkey = (gene, variant)
        if pkey not in pairs: skipped.append(("no_pair_csv", variant)); continue
        pair = pairs[pkey]
        wt_seq  = pair["wt_sequence"].strip()
        mut_seq = pair["mut_sequence"].strip()
        if not wt_seq or not mut_seq: skipped.append(("empty_seq", variant)); continue

        # MUT
        d = nuclei_root / variant
        if d.exists():
            ents = by_key.get(variant, [])
            n_use = min(num_nuclei, len(ents))
            mp, gp = [], []
            for i in range(n_use):
                f = d / f"{variant}_{i:04d}_nuc3d.npy"
                if f.exists():
                    mp.append(str(f)); gp.append(ents[i]["output_file"])
            if mp:
                tasks.append({
                    "sample_key": variant, "role": "mut", "gene": gene, "variant": variant,
                    "seq": mut_seq, "loc_label": LOCATION_MAP.get(smart_pred, -1),
                    "loc_name": smart_pred, "gt_loc_name": gt_mut_loc,
                    "wt_loc_name": wt_loc_name, "nuc_paths": mp, "gt_2d_paths": gp,
                })
            else:
                skipped.append(("missing_mut_nuc_files", variant))
        else:
            skipped.append(("missing_mut_nuclei", variant))

        # WT (per gene, dedup)
        if gene in seen_wt: continue
        seen_wt.add(gene)
        d = nuclei_root / gene
        if d.exists():
            ents = by_key.get(gene, [])
            n_use = min(num_nuclei, len(ents))
            mp, gp = [], []
            for i in range(n_use):
                f = d / f"{gene}_{i:04d}_nuc3d.npy"
                if f.exists():
                    mp.append(str(f)); gp.append(ents[i]["output_file"])
            if mp:
                tasks.append({
                    "sample_key": gene, "role": "wt", "gene": gene, "variant": gene,
                    "seq": wt_seq, "loc_label": LOCATION_MAP.get(wt_loc_name, -1),
                    "loc_name": wt_loc_name, "gt_loc_name": wt_loc_name,
                    "wt_loc_name": wt_loc_name, "nuc_paths": mp, "gt_2d_paths": gp,
                })
            else:
                skipped.append(("missing_wt_nuc_files", gene))
        else:
            skipped.append(("missing_wt_nuclei", gene))
    return tasks, skipped


# ── Per-task inference ──────────────────────────────────────────────────────

def _norm01(a, plo=1, phi=99.5):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [plo, phi])
    if hi > lo: return np.clip((a - lo) / (hi - lo), 0, 1)
    return np.zeros_like(a)


def save_inference_preview(pred_3d, nuc_3d, gt_2d_path, save_path,
                            title="", subtitle="", cmap="viridis"):
    """Save 3-view preview for one inference sample.

    Layout (true-aspect, no stretching):
        col GT_2D  col Pred
        Row XY (H=H_pred):  [GT 2D protein]    [Pred XY]
        Row XZ (D=D_pred):  [Nuc XY (proxy)]   [Pred XZ]
        Row YZ (D=D_pred):  [empty]            [Pred YZ]
    """
    D, H, W = pred_3d.shape
    pr = _norm01(np.clip(pred_3d, 0, None))
    p_xy = pr.max(axis=0); p_xz = pr.max(axis=1); p_yz = pr.max(axis=2)
    nuc_xy = _norm01(nuc_3d.max(axis=0))

    gt2d_protein = None
    if gt_2d_path and os.path.exists(gt_2d_path):
        try:
            arr = np.load(gt_2d_path)
            # (2, H, W) — channel 0 = DNA, channel 1 = protein
            gt2d_protein = _norm01(arr[1] if arr.ndim == 3 and arr.shape[0] >= 2 else arr)
        except Exception:
            pass

    px = 0.04
    fig_w = 2 * W * px + 0.6
    fig_h = (H + 2 * D) * px + 1.0
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(3, 2, height_ratios=[H, D, D], hspace=0.18, wspace=0.06)

    # Row 1: GT 2D protein  vs  Pred XY
    ax = fig.add_subplot(gs[0, 0])
    if gt2d_protein is not None:
        ax.imshow(gt2d_protein, cmap=cmap, vmin=0, vmax=1, aspect="equal")
        ax.set_title("GT 2D protein", fontsize=9)
    else:
        ax.text(0.5, 0.5, "GT 2D unavailable", ha="center", va="center")
        ax.set_xticks([]); ax.set_yticks([])
    ax_p = fig.add_subplot(gs[0, 1])
    ax_p.imshow(p_xy, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    ax_p.set_title("PRED XY", fontsize=9)

    # Row 2: nuc XY (context) | Pred XZ
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(nuc_xy, cmap="gray", vmin=0, vmax=1, aspect="equal")
    ax.set_title("nuclei XY (input)", fontsize=8)
    ax_p = fig.add_subplot(gs[1, 1])
    ax_p.imshow(p_xz, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    ax_p.set_title("PRED XZ", fontsize=9)

    # Row 3: empty | Pred YZ
    ax = fig.add_subplot(gs[2, 0]); ax.set_axis_off()
    ax_p = fig.add_subplot(gs[2, 1])
    ax_p.imshow(p_yz, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    ax_p.set_title("PRED YZ", fontsize=9)

    for a in fig.axes:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title + ("\n" + subtitle if subtitle else ""), fontsize=10)
    plt.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def run_one(model, encoder, task, device, scale):
    seq_emb = encoder.encode(task["seq"]).unsqueeze(0)         # [1, 1280]
    nuc = np.stack([np.load(p).astype(np.float32) for p in task["nuc_paths"]])
    nuc_t = torch.from_numpy(nuc).unsqueeze(1).to(device)        # [N,1,D,H,W]
    N = nuc_t.shape[0]
    seq_b = seq_emb.expand(N, -1).contiguous()
    loc_b = torch.full((N,), task["loc_label"], dtype=torch.long, device=device)
    samples = model.sample_given_nuclei(
        nuclei=nuc_t, seq_emb=seq_b, loc_label=loc_b,
        guidance_scale=scale,
    )
    return samples.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",      required=True)
    parser.add_argument("--cascade_csv", required=True)
    parser.add_argument("--pair_csv",    required=True)
    parser.add_argument("--manifest",    required=True)
    parser.add_argument("--nuclei_root", required=True)
    parser.add_argument("--esm_dir",     required=True)
    parser.add_argument("--out_dir",     required=True)
    parser.add_argument("--num_nuclei",  type=int, default=3)
    parser.add_argument("--guidance_scale", type=float, default=4.0)
    parser.add_argument("--cfg_rescale",    type=float, default=0.7,
                        help="CFG-rescale factor in [0,1]. 0=vanilla CFG; "
                             "0.7=robust default preventing collapse on OOD inputs.")
    parser.add_argument("--gpus",        default=None)
    parser.add_argument("--limit",       type=int, default=0)
    parser.add_argument("--sample_batch_size", type=int, default=6,
                        help="DDPM units per UNet pass (1 unit = 1 nuclei). "
                             "6 ≈ 2 typical tasks (num_nuclei=3); raise on 40G+ GPUs.")
    parser.add_argument("--save_previews", action="store_true", default=True,
                        help="Save 3-view preview PNG per task (representative nuc=0).")
    parser.add_argument("--no_previews", dest="save_previews", action="store_false")
    args = parser.parse_args()

    is_ddp, rank, world_size, local_rank = setup_dist_inf()
    if not is_ddp and args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if rank == 0:
        log.info(f"DDP: {is_ddp}  world_size: {world_size}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "predictions"
    cache_dir = out_dir / "esm_cache"
    prev_dir  = out_dir / "previews"
    if rank == 0:
        pred_dir.mkdir(exist_ok=True); cache_dir.mkdir(exist_ok=True)
        if args.save_previews: prev_dir.mkdir(exist_ok=True)
    if is_ddp:
        dist.barrier()

    # Build all tasks (every rank builds independently — deterministic order)
    tasks, skipped = build_tasks(args.cascade_csv, args.pair_csv,
                                  args.manifest, args.nuclei_root,
                                  num_nuclei=args.num_nuclei)
    if rank == 0:
        log.info(f"Built {len(tasks)} tasks (skipped {len(skipped)})")
    if args.limit > 0:
        tasks = tasks[:args.limit]

    # Shard tasks across ranks
    tasks_rank = tasks[rank::world_size]
    log.info(f"[rank {rank}] handling {len(tasks_rank)} tasks")

    encoder = ESMEncoder(args.esm_dir, cache_dir, device,
                          max_length=cfg.get("max_length", 1022))
    model = load_v2_model(cfg, device)

    index_rows = []
    failed     = []
    t_start    = time.time()

    # ── Helpers for finalizing a single task (meta.json + preview) ──────────
    def _write_meta(task):
        meta_p = pred_dir / task["sample_key"] / "meta.json"
        with open(meta_p, "w") as f:
            json.dump({
                "sample_key": task["sample_key"], "role": task["role"],
                "gene": task["gene"], "variant": task["variant"],
                "loc_label": task["loc_label"], "loc_name": task["loc_name"],
                "gt_loc_name": task["gt_loc_name"], "wt_loc_name": task["wt_loc_name"],
                "n_nuclei": len(task["nuc_paths"]),
                "nuc_paths": task["nuc_paths"], "gt_2d_paths": task["gt_2d_paths"],
                "guidance_scale": args.guidance_scale,
            }, f, indent=2)

    def _write_preview(task):
        if not args.save_previews: return
        try:
            save_dir = pred_dir / task["sample_key"]
            expected = [save_dir / f"{task['role']}_nuc{i:02d}_pred.npy"
                        for i in range(len(task["nuc_paths"]))]
            pred0 = np.load(str(expected[0])).astype(np.float32)
            if pred0.ndim == 4: pred0 = pred0[0]
            nuc0 = np.load(task["nuc_paths"][0]).astype(np.float32)
            if nuc0.ndim == 4: nuc0 = nuc0[0]
            gt2d = task["gt_2d_paths"][0] if task["gt_2d_paths"] else ""
            title = (f"{task['sample_key']}  [{task['role']}]  "
                     f"loc_used={task['loc_name']}")
            subtitle = (f"gene={task['gene']}  variant={task['variant']}  "
                        f"gt_mut_loc={task['gt_loc_name']}  "
                        f"wt_loc={task['wt_loc_name']}  scale={args.guidance_scale}")
            save_inference_preview(
                pred_3d=pred0, nuc_3d=nuc0, gt_2d_path=gt2d,
                save_path=str(prev_dir / f"{task['sample_key']}_{task['role']}.png"),
                title=title, subtitle=subtitle,
            )
        except Exception as e:
            log.warning(f"[rank {rank}] preview failed {task['sample_key']}: {e}")

    # ── Phase 1: classify tasks (cached vs todo) and build flat unit list ───
    # A "unit" = (task, nuc_idx) — what we batch over the DDPM call.
    # Different tasks may have different num_nuclei, so we flatten then chunk.
    todo_units    = []   # need fresh sampling
    fully_cached  = []   # all .npy exist (auto-rescue: write meta.json if missing)
    for task in tasks_rank:
        save_dir = pred_dir / task["sample_key"]
        save_dir.mkdir(parents=True, exist_ok=True)
        meta_p = save_dir / "meta.json"
        expected = [save_dir / f"{task['role']}_nuc{i:02d}_pred.npy"
                    for i in range(len(task["nuc_paths"]))]
        existing = [p.exists() for p in expected]
        if all(existing):
            # Rescue: prior run may have written .npy but crashed before meta.json
            if not meta_p.exists():
                _write_meta(task); _write_preview(task)
            fully_cached.append((task, expected))
            continue
        for i, ok in enumerate(existing):
            if not ok:
                todo_units.append({
                    "task": task, "nuc_idx": i,
                    "nuc_path": task["nuc_paths"][i],
                    "save_path": expected[i],
                })

    # Add cached rows
    for task, expected in fully_cached:
        for i, p in enumerate(expected):
            index_rows.append({
                "sample_key": task["sample_key"], "role": task["role"],
                "gene": task["gene"], "variant": task["variant"],
                "nuc_idx": i, "pred_path": str(p),
                "nuc_path": task["nuc_paths"][i],
                "gt_2d_path": task["gt_2d_paths"][i] if i < len(task["gt_2d_paths"]) else "",
                "loc_name": task["loc_name"], "gt_loc_name": task["gt_loc_name"],
                "wt_loc_name": task["wt_loc_name"],
                "guidance_scale": args.guidance_scale,
            })
    log.info(f"[rank {rank}] cached={len(fully_cached)} tasks fully done, "
             f"todo={len(todo_units)} units across {len({id(u['task']) for u in todo_units})} tasks")

    # ── Phase 2: pre-encode unique sequences (cached on disk by ESMEncoder) ─
    seq_cache = {}
    for u in todo_units:
        s = u["task"]["seq"]
        if s not in seq_cache:
            seq_cache[s] = encoder.encode(s).cpu()      # keep on CPU; move per batch

    # ── Phase 3: batched DDPM sampling (across tasks) ───────────────────────
    # meta.json + preview are written INCREMENTALLY here as soon as each task's
    # last unit lands on disk → SIGHUP-safe resume on next run.
    B = max(1, args.sample_batch_size)
    chunks = [todo_units[i:i + B] for i in range(0, len(todo_units), B)]
    desc = f"rank{rank} infer (B={B})" if is_ddp else f"Inference (B={B})"
    pbar = tqdm(chunks, desc=desc, ncols=120) if rank == 0 else chunks
    finalized = set()
    for chunk in pbar:
        try:
            nuc_arrs = [np.load(u["nuc_path"]).astype(np.float32) for u in chunk]
            nuc_t = torch.from_numpy(np.stack(nuc_arrs)).unsqueeze(1).to(device)   # [B,1,D,H,W]
            seq_b = torch.stack([seq_cache[u["task"]["seq"]] for u in chunk]).to(device)
            loc_b = torch.tensor([u["task"]["loc_label"] for u in chunk],
                                  dtype=torch.long, device=device)
            samples = model.sample_given_nuclei(
                nuclei=nuc_t, seq_emb=seq_b, loc_label=loc_b,
                guidance_scale=args.guidance_scale,
                cfg_rescale=args.cfg_rescale,
            ).cpu().numpy()
        except Exception as e:
            log.warning(f"[rank {rank}] batch sample failed (size={len(chunk)}): {e}")
            for u in chunk:
                failed.append({"task": u["task"]["sample_key"],
                                "role": u["task"]["role"], "err": str(e)})
            continue

        for u, sample in zip(chunk, samples):
            arr = sample[0] if sample.ndim == 4 else sample   # [1,D,H,W] or [D,H,W]
            np.save(str(u["save_path"]), arr.astype(np.float32))
            task = u["task"]
            i = u["nuc_idx"]
            index_rows.append({
                "sample_key": task["sample_key"], "role": task["role"],
                "gene": task["gene"], "variant": task["variant"],
                "nuc_idx": i, "pred_path": str(u["save_path"]),
                "nuc_path": task["nuc_paths"][i],
                "gt_2d_path": task["gt_2d_paths"][i] if i < len(task["gt_2d_paths"]) else "",
                "loc_name": task["loc_name"], "gt_loc_name": task["gt_loc_name"],
                "wt_loc_name": task["wt_loc_name"],
                "guidance_scale": args.guidance_scale,
            })
            # Finalize task when its last unit is on disk
            tid = id(task)
            if tid in finalized: continue
            save_dir = pred_dir / task["sample_key"]
            expected = [save_dir / f"{task['role']}_nuc{j:02d}_pred.npy"
                        for j in range(len(task["nuc_paths"]))]
            if all(p.exists() for p in expected):
                _write_meta(task); _write_preview(task)
                finalized.add(tid)

    # ── Save per-rank shard, then rank 0 aggregates ──────────────────────
    shard_p = out_dir / f"_shard_rank{rank}.csv"
    if index_rows:
        with open(shard_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(index_rows[0].keys()))
            w.writeheader()
            for r in index_rows:
                w.writerow(r)
    if failed:
        with open(out_dir / f"_failed_rank{rank}.json", "w") as f:
            json.dump(failed, f, indent=2)

    if is_ddp:
        dist.barrier()

    if rank == 0:
        all_rows = []
        for shard in sorted(out_dir.glob("_shard_rank*.csv")):
            with open(shard) as f:
                all_rows.extend(list(csv.DictReader(f)))
        if all_rows:
            with open(out_dir / "inference_index.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
                w.writeheader()
                for r in all_rows:
                    w.writerow(r)
            log.info(f"Aggregated {len(all_rows)} rows -> inference_index.csv")
        # Cleanup shards
        for shard in out_dir.glob("_shard_rank*.csv"):
            shard.unlink()
        all_failed = []
        for fp in out_dir.glob("_failed_rank*.json"):
            with open(fp) as f:
                all_failed.extend(json.load(f))
            fp.unlink()
        if all_failed:
            with open(out_dir / "failed_tasks.json", "w") as f:
                json.dump(all_failed, f, indent=2)
            log.warning(f"{len(all_failed)} tasks failed total")
        log.info(f"Total elapsed: {(time.time()-t_start)/60:.1f} min")

    cleanup_dist()


if __name__ == "__main__":
    main()
