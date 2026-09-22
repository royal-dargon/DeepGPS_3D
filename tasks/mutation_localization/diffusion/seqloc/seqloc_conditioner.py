"""
SeqLocConditioner — minimal V2 conditioning for (seq_emb, loc_label) joint conditioning.

Design philosophy (vs V1 MutLocConditioner):
  V1 used cross-protein training + site_delta + aux CE loss to force the model
  to follow loc_label even when seq_emb disagreed. This destroyed seq_emb's
  fine-grained control (cross-protein WT vs MUT cosine ≈ 0.018 in eval).

  V2 keeps seq_emb's main pathway intact. loc_label is added as a small
  increment via additive fusion, and Classifier-Free Guidance (CFG) gives
  inference-time control over how much loc_label influences generation.

UNet compatibility (CRITICAL):
  Original baseline UNet's SequenceConditioningModule directly consumes raw
  ESM2 mean-pool embeddings (NO LayerNorm). The conditioner must therefore
  output values whose distribution matches raw seq_emb at initialization,
  otherwise the pretrained UNet weights become OOD on the first batch.

Architecture:
    seq_emb   [B, 1280]  — raw ESM2 mean-pool, distribution preserved
    loc_label [B] int 0-7 or 8 (UNCOND)
    loc_emb   = LocEmbedding(loc_label)              [B, 256]
    loc_full  = LayerNorm(loc_emb) → MLP → [B, 1280]   (init: zeros via final layer)
    cond      = seq_emb + loc_full                    [B, 1280]

  At init, loc_full = 0 → cond = seq_emb (identity to baseline UNet's input).
  After training, loc_full carries the loc-specific increment.
  No global LayerNorm on cond → preserves baseline UNet's expected input statistics.

Output dim = 1280 = seq_dim, so the pretrained UNet3D needs NO modification.

CFG:
    Training:  with prob `class_drop_prob`, replace loc_label with UNCOND_IDX
    Inference: cond_pred   = unet(x, t, fuse(seq, loc))
               uncond_pred = unet(x, t, fuse(seq, UNCOND))
               guided = uncond_pred + scale * (cond_pred - uncond_pred)
    seq_emb is NEVER dropped — only loc varies between cond and uncond.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

LOCATION_NAMES = [
    "cytoplasm", "ER", "nucleus", "mitochondria",
    "plasma_membrane", "Golgi", "vesicles", "cytoskeleton",
]
LOCATION_MAP = {n: i for i, n in enumerate(LOCATION_NAMES)}
LOCATION_MAP["Vesicles"] = 6
N_LOC_CLASSES = 8
UNCOND_LOC_IDX = N_LOC_CLASSES   # 8 = unconditional token


class SeqLocConditioner(nn.Module):
    """Additive fusion of seq_emb and loc_label embedding.

    Output dim = seq_dim (1280) so original UNet conditioning interface stays.

    Initialization invariant:
      cond(seq, any_loc) == seq    (because final loc projection layer = 0)
    This is critical: at start of fine-tuning, the pretrained UNet receives
    EXACTLY the same seq_emb it was trained on, ensuring no OOD shock.
    """

    def __init__(
        self,
        seq_dim: int = 1280,
        loc_emb_dim: int = 256,
        n_loc_classes: int = N_LOC_CLASSES,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_dim = seq_dim
        self.uncond_idx = n_loc_classes      # 8

        # +1 for unconditional (UNCOND_LOC_IDX)
        self.loc_embedding = nn.Embedding(n_loc_classes + 1, loc_emb_dim)

        # Project loc embedding into seq_dim space.
        # Inner LayerNorm normalizes the loc-side signal only (does NOT touch seq_emb).
        # Final Linear layer is zero-initialized → loc_full = 0 at start → cond = seq_emb.
        self.loc_proj = nn.Sequential(
            nn.LayerNorm(loc_emb_dim),
            nn.Linear(loc_emb_dim, seq_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(seq_dim, seq_dim),
        )
        # Zero-init: ensures loc_full = 0 at initialization,
        # so cond = seq_emb + 0 = seq_emb (identical to baseline UNet's input).
        nn.init.zeros_(self.loc_proj[-1].weight)
        nn.init.zeros_(self.loc_proj[-1].bias)

    def forward(
        self,
        seq_emb:        torch.Tensor,                    # [B, 1280]
        loc_label:      Optional[torch.Tensor] = None,   # [B] int
        drop_loc_mask:  Optional[torch.Tensor] = None,   # [B] bool: True→drop loc
    ) -> torch.Tensor:
        B = seq_emb.shape[0]
        device = seq_emb.device

        if loc_label is None:
            loc_idx = torch.full((B,), self.uncond_idx, device=device, dtype=torch.long)
        else:
            loc_idx = loc_label.long().clone()

        # CFG training dropout: replace loc with UNCOND token
        if drop_loc_mask is not None:
            loc_idx = torch.where(
                drop_loc_mask,
                torch.full_like(loc_idx, self.uncond_idx),
                loc_idx,
            )

        loc_emb  = self.loc_embedding(loc_idx)         # [B, loc_emb_dim]
        loc_full = self.loc_proj(loc_emb)              # [B, seq_dim]; init = 0

        # Additive residual: seq_emb is preserved exactly at init.
        # No outer LayerNorm — preserves baseline UNet's expected input distribution.
        cond = seq_emb + loc_full
        return cond

    def uncond_forward(self, seq_emb: torch.Tensor) -> torch.Tensor:
        """Unconditional pass for CFG: drops only loc, keeps seq_emb."""
        return self.forward(seq_emb, loc_label=None)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

