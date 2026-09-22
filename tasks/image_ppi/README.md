# Image-based PPI prediction

This task asks whether 3D localization images — real or DeepGPS-3D-generated —
carry protein–protein-interaction (PPI) signal, and whether fusing image and
sequence improves prediction. A symmetric pair classifier is trained in three
modalities across three image regimes.

## Dataset

`../../data/image_ppi/ppi_pair_split.csv` — 10,354 unique, protein-disjoint
gene pairs with balanced labels: train 10,064 (5,032 +/5,032 −), validation 144
(72/72), test 146 (73/73). Columns:

```
gene_a, gene_b, label, pval, enrichment, source, split
```

`label`: 1 = interacting, 0 = non-interacting (from OpenCell IP-MS). Per-view
image file paths are **not** shipped; regenerate real volumes with the
preprocessing pipeline and generated volumes with the baseline diffusion model.
All reported test metrics collapse repeated image views back to these unique
pairs.

## Modalities and regimes

- **Modalities** (`--modality`): `sequence`, `image`, `multimodal`.
- **Image regimes** (`--train_mode`): `real` (OpenCell volumes), `generated`
  (diffusion volumes), `mixed` (both).

Architecture: the image tower is a symmetric 4-block 3D CNN (→128-d per
protein); the sequence tower is an MLP over the fixed 1,280-d ESM2 embedding
(→128-d). Two protein embeddings are combined symmetrically as
`[a+b, |a−b|, a*b]` (invariant to swapping A/B) and classified with an MLP.
The multimodal model is a staged `pair_gate` fusion that initializes its towers
from the trained unimodal checkpoints and learns a gate + residual over the two
modalities.

## Training

Run from the `tasks/` directory so `image_ppi` resolves as a package.

**Sequence-only** (always uses real ESM2 embeddings):

```bash
cd tasks
python -m image_ppi.train --modality sequence --train_mode real \
    --out outputs/image_ppi/seq_real
```

**Image-only** (choose the regime; published runs aggregate multiple views per
pair):

```bash
python -m image_ppi.train --modality image --train_mode real --use_pair_views \
    --out outputs/image_ppi/image_real
# regenerate --train_mode generated / mixed for the other regimes
```

**Sequence + image staged fusion** (initialize from the unimodal checkpoints):

```bash
python -m image_ppi.staged_fusion.train --train_mode mixed --generated_ratio 0.5 \
    --image_checkpoint    outputs/image_ppi/image_real/best.pt \
    --sequence_checkpoint outputs/image_ppi/seq_real/best.pt \
    --out outputs/image_ppi/mm_staged
```

Evaluate with `python -m image_ppi.eval` (and
`python -m image_ppi.staged_fusion.eval` for fusion); pass
`--aggregate_eval_by_pair` to reduce views to one score per pair.

## Notes

- `--pair_csv` defaults to the shipped `data/image_ppi/ppi_pair_split.csv`.
  `--real_split_csv` and `--generated_metadata_csv` point at the protein-level
  image split and generated-image metadata, which you produce locally (not
  shipped) — see the defaults/placeholders in `train.py`.
- If your image split CSV stores absolute paths from another machine, set the
  environment variable `DEEPGPS3D_LEGACY_IMAGE_ROOT` so `data.py` can rewrite
  them to your local root.
- Training uses BCE-with-logits, AdamW (lr 1e-4), dropout 0.25, early stopping
  on validation AUROC, seed 42. The classification threshold is selected on the
  validation split (Youden) and frozen for test.
- No trained weights or turnkey inference commands are released for this
  exploratory task.
