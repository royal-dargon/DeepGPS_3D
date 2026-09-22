# DeepGPS-3D

**DeepGPS-3D** is a conditional 3D diffusion model that predicts a protein's
three-dimensional subcellular localization volume from (1) a matched nuclear 3D
volume and (2) the protein's amino-acid sequence (encoded with ESM2). On top of
this baseline generator, the repository provides two downstream biological
tasks:

1. **Baseline DeepGPS-3D** — nucleus + sequence → predicted 3D protein-distribution volume.
2. **Protein variant localization** — predict whether/where a missense variant changes localization, and generate the corresponding image (two routes).
3. **Image-based PPI prediction** — predict protein–protein interactions from localization images (real or generated), sequence, or a fusion of both.

Pretrained weights and a ready-to-run demo are provided for the **baseline**
model.

---

## Repository structure

```
DeepGPS_3D/
├── src/                     # Baseline model: config, 3D U-Net, DDPM, training, demo & eval
│   ├── model/               #   diffusion.py, unet_3d.py
│   ├── data/                #   dataset.py, sequence_utils.py, preprocess_protein_sequences.py
│   ├── utils/               #   make_split_csv.py, run_eval.py
│   ├── train.py             #   distributed training entry point
│   └── demo_infer.py        #   standalone single-sample inference (marquee demo)
├── process_data/            # Image preprocessing (Cellpose segmentation + 64x144x144 cropping)
├── tasks/
│   ├── mutation_localization/
│   │   ├── sequence/        #   Route 1 (label prediction) + Route 2 (embedding) ESM2 models
│   │   └── diffusion/       #   Route 1 label-conditioned image-generation fine-tuning
│   └── image_ppi/           # PPI prediction: sequence / image / staged fusion
├── data/                    # Dataset split tables (no raw images/volumes)
│   ├── opencell_proteins.tsv
│   ├── mutation_localization/{train,valid,test}_pairs.csv
│   └── image_ppi/ppi_pair_split.csv
├── example/                 # Two test-set proteins for the baseline demo (WASL, TRIM28)
├── configs/baseline.yaml    # Baseline hyperparameters (mirrors src/config.py)
├── scripts/                 # setup_env, preprocessing, training, weight download
├── requirements.txt / environment.yml
└── LICENSE
```

---

## Installation

```bash
# Option A: conda (recommended)
bash scripts/setup_env.sh
conda activate deepgps3d

# Option B: pip
conda create -n deepgps3d python=3.10 -y && conda activate deepgps3d
pip install -r requirements.txt
```

Install a CUDA-matched PyTorch build for GPU training/inference (see
<https://pytorch.org/get-started/locally/>). ESM2-650M
(`facebook/esm2_t33_650M_UR50D`) is downloaded automatically from the Hugging
Face Hub on first use; set `HF_ENDPOINT` to use a mirror if needed.

---

## Data

DeepGPS-3D is trained on [OpenCell](https://opencell.czbiohub.org/) confocal
volumes. We provide the **tables** needed to reproduce the splits, but not the raw
images or processed volumes (which are large and must be regenerated locally):

| File | Contents |
|---|---|
| `data/opencell_proteins.tsv` | 1,310 proteins: gene, UniProt id, sequence, 8-class localization label, and train/val/test split (1,048 / 131 / 131). |
| `data/mutation_localization/{train,valid,test}_pairs.csv` | 2,599 gene-disjoint variant pairs (1,791 / 418 / 390) with WT/mutant sequences, localization labels, and pair type. |
| `data/image_ppi/ppi_pair_split.csv` | 10,354 unique protein pairs (10,064 / 144 / 146) with PPI label and OpenCell enrichment/p-value. Image/view file paths are **not** included; regenerate them with the preprocessing pipeline. |

The 8-class localization scheme (index 0–7): `cytoplasm, ER, nucleus,
mitochondria, plasma_membrane, Golgi, vesicles, cytoskeleton`.

---

## Task 1 — Data preprocessing

**Images.** Segment nuclei with Cellpose and crop paired nucleus/protein
volumes to `64 × 144 × 144` voxels centered on each nucleus centroid:

```bash
# Process proteins [start, end] from all_name.txt on a given GPU.
bash scripts/preprocess_images.sh 0 99 0
# or directly:
python process_data/batch_process.py --start_idx 0 --end_idx 99 --gpu_id 0
```

Raw stacks are read from `data/raw_data`; outputs are written to
`data/process_data/<protein>/{nuc,pro,mask}/`.

**Sequences.** Encode each protein with ESM2-650M into a 1,280-d embedding saved
as `<protein>_esm_650M_embedding.npz`:

```bash
bash scripts/preprocess_sequences.sh 0                       # GPU 0
# or:
python src/data/preprocess_protein_sequences.py \
    --data-path data/process_data --output-dir data/process_data \
    --esm-model facebook/esm2_t33_650M_UR50D --device cuda
```

---

## Task 2 — Baseline DeepGPS-3D

### Train

```bash
# Build the protein-level split CSV, then train (distributed).
python -m src.utils.make_split_csv
bash scripts/train_baseline.sh 4          # 4 GPUs
# or directly:
torchrun --nproc_per_node=4 src/train.py
```

Hyperparameters live in `src/config.py` / `configs/baseline.yaml`: 1000-step
linear DDPM (β 1e-4→0.02), 3D U-Net (channels 32/64/128/256, bottleneck
attention), AdamW lr 1e-4, batch size 6 × grad-accum 2, 50 epochs, seed 42.

### Download pretrained weights

The baseline checkpoint is hosted on the Hugging Face Hub at
**[migi-null/DeepGPS-3D](https://huggingface.co/migi-null/DeepGPS-3D)**:

```bash
python scripts/download_weights.py --output weights/best_model.pth
```

### Demo inference (runs out of the box)

Two test-set proteins are bundled under `example/` (nucleus volume + ESM2
embedding + a reference volume with ground truth). After downloading the
weights, generate a prediction and projection figures:

```bash
python -m src.demo_infer \
    --checkpoint weights/best_model.pth \
    --nuclei     example/WASL/WASL_nuclei.npy \
    --embedding  example/WASL/WASL_esm_650M_embedding.npz \
    --reference  example/WASL/WASL_reference.npz \
    --output     outputs/WASL_pred \
    --guidance-scale 3.0 --device cuda

python -m src.demo_infer \
    --checkpoint weights/best_model.pth \
    --nuclei     example/TRIM28/TRIM28_nuclei.npy \
    --embedding  example/TRIM28/TRIM28_esm_650M_embedding.npz \
    --reference  example/TRIM28/TRIM28_reference.npz \
    --output     outputs/TRIM28_pred \
    --guidance-scale 3.0 --device cuda
```

Each run writes `<output>.npz` (the predicted volume) plus a center-slice PNG
and a GT-vs-Prediction projection grid. On CPU this takes a while (1000 reverse
steps); a single GPU is recommended. To run the full held-out evaluation with
metrics, use `python -m src.utils.run_eval` (requires the processed dataset and
`train_val_split.csv`).

---

## Task 3 — Protein variant localization (training only)

Predict whether/where a missense variant relocalizes a protein, then generate
the corresponding 3D image. See `tasks/mutation_localization/README.md` for
full details. Two routes share the variant-pair dataset in
`data/mutation_localization/`.

**Route 1 — explicit label cascade + label-conditioned diffusion.**

```bash
cd tasks/mutation_localization/sequence

# Stage 1: binary mislocalization classifier
python train_misloc_binary.py       --config configs/misloc_binary.yaml       --gpus 0
# Stage 2: 8-class mutant-localization predictor
python train_misloc_localization.py --config configs/misloc_localization.yaml --gpus 0
# Cascade the two stages into a per-mutant predicted label
python cascade_predict.py --v7_ckpt outputs/misloc_binary/best_model.pt \
    --v9_ckpt outputs/misloc_localization/best_model.pt \
    --pair_dir ../../../data/mutation_localization --threshold 0.5 --gpus 0

# Image generation: fine-tune the baseline diffusion on the predicted label
cd ../diffusion
python train_seqloc_diffusion.py --config configs/baseline_loc.yaml            # single GPU
# or: torchrun --nproc_per_node=4 train_seqloc_diffusion.py --config configs/baseline_loc.yaml
```

**Route 2 — implicit embedding control (ESM2 twin fine-tuning).** Only the
sequence encoder is fine-tuned; image generation is inference with the
unchanged baseline diffusion (not a separate training command).

```bash
cd tasks/mutation_localization/sequence
python train_misloc_embedding.py --config configs/misloc_embedding.yaml --gpus 0
```

---

## Task 4 — Image-based PPI prediction (training only)

Predict PPIs from localization images, sequence, or a fusion of both. See
`tasks/image_ppi/README.md`. Run from the `tasks/` directory so `image_ppi`
resolves as a package:

```bash
cd tasks

# Sequence-only
python -m image_ppi.train --modality sequence --train_mode real \
    --out outputs/image_ppi/seq_real

# Image-only (real / generated / mixed)
python -m image_ppi.train --modality image --train_mode real --use_pair_views \
    --out outputs/image_ppi/image_real

# Sequence + image staged fusion
python -m image_ppi.staged_fusion.train --train_mode mixed --generated_ratio 0.5 \
    --image_checkpoint outputs/image_ppi/image_real/best.pt \
    --sequence_checkpoint outputs/image_ppi/seq_real/best.pt \
    --out outputs/image_ppi/mm_staged
```

The image regimes require processed real volumes and (for `generated`/`mixed`)
diffusion-generated volumes, produced with the preprocessing and baseline
pipelines above.

---

## Model weights

- **Baseline DeepGPS-3D** weights: **[migi-null/DeepGPS-3D](https://huggingface.co/migi-null/DeepGPS-3D)** on the Hugging Face Hub (`best_model.pth`, ~185 MB).


---

## Citation

If you use DeepGPS-3D, please cite this work:

```bibtex
@article{deepgps3d2026,
  title   = {Deep generative prediction of three-dimensional protein localization phenotypes},
  author  = {Yao-Qi Chen, Jinzhe Li, Yuxian Wu, Yandong Liu, Guo-Hua Yuan, Nanqing Dong, Li Yang},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
