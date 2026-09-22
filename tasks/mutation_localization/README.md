# Protein variant localization and image generation

This task predicts whether — and to where — a missense variant changes a
protein's subcellular localization, and generates the corresponding 3D
localization image. Two complementary routes are provided; both share the
gene-disjoint variant-pair dataset in `../../data/mutation_localization/`.

## Dataset

`data/mutation_localization/{train,valid,test}_pairs.csv` — 2,599 sequence
pairs from 913 genes, split gene-disjointly into 1,791 / 418 / 390 pairs
(643 / 135 / 135 genes, zero cross-split gene overlap). Columns:

```
gene, variant, mutation, wt_sequence, mut_sequence,
wt_primary_location, mut_primary_location, primary_location,
label, split, pair_type
```

`label`: 0 = same localization, 1 = different localization. The 8-class
localization scheme (index 0–7) is
`cytoplasm, ER, nucleus, mitochondria, plasma_membrane, Golgi, vesicles, cytoskeleton`.

## Route 1 — explicit label cascade + label-conditioned diffusion

Predict a discrete localization label, then drive image generation with it.

**Stage 1 — binary mislocalization.** A frozen ESM2-650M paired
discriminator over WT/mutant embedding differences.

```bash
cd sequence
python train_misloc_binary.py --config configs/misloc_binary.yaml --gpus 0
```

**Stage 2 — 8-class mutant localization.** A conditional predictor combining
pooled mutant features, a mutation-centered local-attention feature, and the
known WT localization.

```bash
python train_misloc_localization.py --config configs/misloc_localization.yaml --gpus 0
```

**Cascade.** Combine the two stages into a per-mutant predicted label
(`cascade_test_predictions.csv`):

```bash
python cascade_predict.py \
    --v7_ckpt outputs/misloc_binary/best_model.pt \
    --v9_ckpt outputs/misloc_localization/best_model.pt \
    --pair_dir ../../../data/mutation_localization \
    --threshold 0.5 --gpus 0
```

**Image generation.** Fine-tune the baseline diffusion model so a learnable
localization increment is added to the 1,280-d sequence condition (the final
conditioner layer is zero-initialized, so training starts from the baseline
condition). Phase A trains only the conditioner; Phase B additionally unfreezes
the U-Net sequence-conditioning modules. Classifier-free guidance drops the
location while retaining the sequence.

```bash
cd ../diffusion
# single GPU
python train_seqloc_diffusion.py --config configs/baseline_loc.yaml
# multi-GPU
torchrun --nproc_per_node=4 train_seqloc_diffusion.py --config configs/baseline_loc.yaml
```

`configs/baseline_loc.yaml` points `pretrained_ckpt` at the baseline weight
(`weights/best_model.pth`, downloaded via `scripts/download_weights.py`) and
`loc_labels_csv` at the 8-class label table produced by
`build_opencell_loc_labels.py`. `data_root` and the inference `--nuclei_root`
are user-supplied OpenCell / test-set image roots (not shipped).

## Route 2 — implicit embedding control (ESM2 twin fine-tuning)

Fine-tune a shared LoRA-adapted ESM2 twin encoder: WT and mutant sequences are
mean-pooled, their difference drives binary classification, and a supervised
contrastive loss is applied to individual embeddings using localization labels.
The fine-tuned single-sequence embedding is then fed directly to the **unchanged
baseline diffusion model**, so localization control is implicit — image
generation is inference, not a separate training step.

```bash
cd sequence
python train_misloc_embedding.py --config configs/misloc_embedding.yaml --gpus 0
```

## Notes

- ESM2 model paths in the configs default to the Hugging Face id
  `facebook/esm2_t33_650M_UR50D`; set a local path if you have the weights
  cached. Sequences longer than the 1,022-residue ESM2 window are truncated.
- No trained weights or turnkey inference commands are released for this
  exploratory task; the code above reproduces training from the shipped splits.
