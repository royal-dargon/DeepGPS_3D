# Baseline demo examples

Two OpenCell **test-set** proteins are bundled here so the baseline
`src/demo_infer.py` runs immediately after downloading the model weights. Both
were held out from baseline training.

| Protein | Sample | Files |
|---|---|---|
| **WASL**  | `WASL_batch0434_sample01`  | `WASL_nuclei.npy`, `WASL_esm_650M_embedding.npz`, `WASL_reference.npz` |
| **TRIM28**| `TRIM28_batch0426_sample01`| `TRIM28_nuclei.npy`, `TRIM28_esm_650M_embedding.npz`, `TRIM28_reference.npz` |

Per protein:

- `*_nuclei.npy` — the nuclear 3D volume, shape `(64, 144, 144)`, min–max
  normalized to `[0, 1]`. This is the spatial condition for generation.
- `*_esm_650M_embedding.npz` — the precomputed ESM2-650M sequence embedding
  (key `embedding`, shape `(1280,)`). This is the sequence condition. You can
  regenerate embeddings for your own proteins with
  `src/data/preprocess_protein_sequences.py`.
- `*_reference.npz` — the ground-truth (`gt`) and previously predicted (`pred`)
  protein volumes for this sample, used only for the GT-vs-Prediction figure.
  It is not an input to generation.

Example run:

```bash
python -m src.demo_infer \
    --checkpoint weights/best_model.pth \
    --nuclei     example/WASL/WASL_nuclei.npy \
    --embedding  example/WASL/WASL_esm_650M_embedding.npz \
    --reference  example/WASL/WASL_reference.npz \
    --output     outputs/WASL_pred \
    --guidance-scale 3.0 --device cuda
```
