#!/usr/bin/env python
"""
train_v2_baseline_loc.py — V2 (seq_emb + loc_label) joint conditional diffusion.

Multi-GPU (DDP via torchrun):
    torchrun --nproc_per_node=N train_v2_baseline_loc.py --config configs/v2_baseline_loc.yaml
Single GPU:
    python train_v2_baseline_loc.py --config configs/v2_baseline_loc.yaml --gpus 0

Two-phase strategy:
    Phase A: freeze UNet, train SeqLocConditioner only (~3M params)
    Phase B: additionally unfreeze UNet.seq_cond_modules (~+2M)

Loss = standard DDPM noise MSE (no aux CE, no cross-protein).
"""

import argparse
import datetime
import logging
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from seqloc.seqloc_conditioner       import SeqLocConditioner, UNCOND_LOC_IDX
from seqloc.diffusion_seqloc         import DiffusionSeqLoc
from seqloc.opencell_loc_dataset     import OpenCellLocDataset, gene_split

logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)


# ── DDP setup ─────────────────────────────────────────────────────────────────

def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank       = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(hours=2),
        )
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main(rank):
    return rank == 0


# ── Diffusion loader (sys.modules cache swap) ─────────────────────────────────

def load_pretrained_diffusion(ckpt_path: str, device: torch.device):
    """Load original Diffusion from re_DeepGPS3D/src/model/diffusion.py."""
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
    new_sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
              for k, v in sd.items()}
    diffusion.load_state_dict(new_sd, strict=False)
    log.info(f"Loaded pretrained diffusion from {ckpt_path}")
    return diffusion


def _base(model):
    return model.module if isinstance(model, DDP) else model


# ── Run epoch ─────────────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, scaler, device, epoch, total_epochs,
              grad_accum, grad_clip, train=True, writer=None, step=0,
              rank=0, sampler=None):
    model.train() if train else model.eval()
    phase = "Train" if train else "Val  "
    if train and sampler is not None:
        sampler.set_epoch(epoch)

    tot = 0.0
    n = 0
    optimizer.zero_grad(set_to_none=True)

    pbar = (tqdm(loader, desc=f"{phase} E{epoch}/{total_epochs}", ncols=115, leave=False)
            if is_main(rank) else loader)

    for bi, batch in enumerate(pbar):
        nuclei  = batch["nuclei"].to(device, non_blocking=True)
        protein = batch["protein"].to(device, non_blocking=True)
        seq_emb = batch["seq_emb"].to(device, non_blocking=True)
        loc     = batch["loc_label"].to(device, non_blocking=True)

        if train:
            with autocast("cuda"):
                out  = model(protein, seq_emb=seq_emb, loc_label=loc, nuclei=nuclei)
                loss = out["loss"] / max(1, grad_accum)
            scaler.scale(loss).backward()
            if (bi + 1) % grad_accum == 0 or (bi + 1) == len(loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip
                )
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
        else:
            with torch.no_grad(), autocast("cuda"):
                out = model(protein, seq_emb=seq_emb, loc_label=loc, nuclei=nuclei)

        l = out["loss"].item()
        tot += l; n += 1; step += 1

        if is_main(rank):
            if isinstance(pbar, tqdm):
                pbar.set_postfix(loss=f"{l:.4f}")
            if train and writer is not None:
                writer.add_scalar(f"{phase}/loss", l, step)

    N = max(n, 1)
    if is_main(rank):
        log.info(f"  [{phase}] E{epoch} loss={tot/N:.4f}")
        if not train and writer is not None:
            writer.add_scalar("Val/loss", tot / N, epoch)
    return tot / N, step


# ── Train phase ───────────────────────────────────────────────────────────────

def train_phase(name, model, train_loader, val_loader, cfg, device, out_dir,
                writer, step0=0, rank=0, is_ddp=False, train_sampler=None):
    epochs    = cfg[f"{name}_epochs"]
    patience  = cfg.get("patience", 5)
    grad_acc  = cfg.get("grad_accum_steps", 2)
    grad_clip = cfg.get("grad_clip", 1.0)

    base = _base(model)

    if name == "phase_a":
        base.freeze_backbone()
        if is_main(rank):
            log.info("Phase A: training SeqLocConditioner only (UNet frozen)")
    else:
        base.unfreeze_seq_cond_modules()
        if is_main(rank):
            log.info("Phase B: + UNet.seq_cond_modules unfrozen")

    if is_main(rank):
        base.print_trainable()

    cond_params = [p for p in base.conditioner.parameters() if p.requires_grad]
    seq_params  = [p for p in base.diffusion.unet.seq_cond_modules.parameters()
                   if p.requires_grad]
    pg = []
    if cond_params:
        pg.append({"params": cond_params, "lr": float(cfg["lr_conditioner"])})
    if seq_params:
        pg.append({"params": seq_params,  "lr": float(cfg["lr_seq_cond"])})
    if not pg:
        raise RuntimeError("No trainable parameters — check freeze_backbone()")

    optimizer = optim.AdamW(pg, weight_decay=float(cfg.get("weight_decay", 0.01)))
    scaler    = GradScaler("cuda")
    best_val  = float("inf"); no_imp = 0
    step      = step0
    ckpt_dir  = Path(out_dir) / "checkpoints"
    if is_main(rank):
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        _, step = run_epoch(
            model, train_loader, optimizer, scaler, device,
            epoch, epochs, grad_acc, grad_clip,
            train=True, writer=writer, step=step,
            rank=rank, sampler=train_sampler,
        )
        val_loss, _ = run_epoch(
            model, val_loader, optimizer, scaler, device,
            epoch, epochs, grad_acc, grad_clip,
            train=False, writer=writer, step=step,
            rank=rank, sampler=None,
        )

        if is_ddp:
            t = torch.tensor(val_loss, device=device)
            dist.all_reduce(t, op=dist.ReduceOp.AVG); val_loss = t.item()

        if is_main(rank):
            if val_loss < best_val:
                best_val = val_loss; no_imp = 0
                torch.save({
                    "epoch":            epoch,
                    "val_loss":         best_val,
                    "conditioner":      base.conditioner.state_dict(),
                    "seq_cond_modules": base.diffusion.unet.seq_cond_modules.state_dict(),
                }, ckpt_dir / f"best_{name}.pt")
                log.info(f"  >> Best saved ({name} val_loss={best_val:.4f})")
            else:
                no_imp += 1

        if is_ddp:
            t = torch.tensor(no_imp, device=device)
            dist.broadcast(t, src=0); no_imp = int(t.item())

        if no_imp >= patience:
            if is_main(rank):
                log.info(f"  Early stop at epoch {epoch}")
            break

    return step, best_val


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpus", default=None,
                        help="CUDA_VISIBLE_DEVICES (single-GPU only; ignored under torchrun)")
    parser.add_argument("--phase", default="both",
                        choices=["phase_a", "phase_b", "both"])
    args = parser.parse_args()

    is_ddp, rank, world_size, local_rank = setup_distributed()
    if not is_ddp and args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if is_main(rank):
        log.info(f"DDP: {is_ddp}  world_size: {world_size}  local_rank: {local_rank}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["output_dir"])
    if is_main(rank):
        out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(out_dir / "tensorboard")) if is_main(rank) else None

    # ── Data ─────────────────────────────────────────────────────────────
    if is_main(rank):
        log.info("Building OpenCellLocDataset...")
    full_ds = OpenCellLocDataset(
        data_root=cfg["data_root"],
        loc_labels_csv=cfg["loc_labels_csv"],
        target_size=cfg.get("target_size", [64, 144, 144]),
    )
    train_idx, val_idx = gene_split(
        full_ds, train_gene_ratio=cfg.get("train_gene_ratio", 0.85),
        seed=cfg.get("seed", 42),
    )
    train_ds = Subset(full_ds, train_idx)
    val_ds   = Subset(full_ds, val_idx)
    if is_main(rank):
        log.info(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    if is_ddp:
        train_sampler = DistributedSampler(train_ds, num_replicas=world_size,
                                            rank=rank, shuffle=True)
        train_loader = DataLoader(
            train_ds, batch_size=cfg["batch_size"], sampler=train_sampler,
            num_workers=cfg.get("num_workers", 4), pin_memory=True, drop_last=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=cfg["batch_size"], shuffle=False,
            num_workers=cfg.get("num_workers", 4), pin_memory=True,
        )
    else:
        train_sampler = None
        train_loader = DataLoader(
            train_ds, batch_size=cfg["batch_size"], shuffle=True,
            num_workers=cfg.get("num_workers", 4), pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=cfg["batch_size"], shuffle=False,
            num_workers=cfg.get("num_workers", 4), pin_memory=True,
        )

    # ── Model ────────────────────────────────────────────────────────────
    diffusion = load_pretrained_diffusion(cfg["pretrained_ckpt"], device)
    conditioner = SeqLocConditioner(
        seq_dim       = cfg.get("seq_dim", 1280),
        loc_emb_dim   = cfg.get("loc_emb_dim", 256),
        n_loc_classes = cfg.get("n_loc_classes", 8),
        dropout       = cfg.get("cond_dropout", 0.1),
    ).to(device)
    if is_main(rank):
        log.info(f"SeqLocConditioner: {conditioner.n_params():,} params")

    model = DiffusionSeqLoc(
        diffusion       = diffusion,
        conditioner     = conditioner,
        class_drop_prob = cfg.get("class_drop_prob", 0.15),
    ).to(device)

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # ── Training ─────────────────────────────────────────────────────────
    step = 0
    if args.phase in ("phase_a", "both"):
        step, _ = train_phase(
            "phase_a", model, train_loader, val_loader,
            cfg, device, out_dir, writer,
            step0=step, rank=rank, is_ddp=is_ddp, train_sampler=train_sampler,
        )
        ckpt_a = Path(out_dir) / "checkpoints" / "best_phase_a.pt"
        if is_ddp:
            dist.barrier()
        if ckpt_a.exists():
            sd = torch.load(ckpt_a, map_location=device, weights_only=False)
            _base(model).conditioner.load_state_dict(sd["conditioner"])
            if is_main(rank):
                log.info("Loaded best phase_a conditioner")

    if args.phase in ("phase_b", "both"):
        train_phase(
            "phase_b", model, train_loader, val_loader,
            cfg, device, out_dir, writer,
            step0=step, rank=rank, is_ddp=is_ddp, train_sampler=train_sampler,
        )

    if writer is not None:
        writer.close()
    if is_main(rank):
        log.info(f"Training complete. Outputs: {out_dir}")
    cleanup_distributed()


if __name__ == "__main__":
    main()
