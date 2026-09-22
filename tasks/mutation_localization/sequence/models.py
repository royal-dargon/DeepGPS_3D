"""
Model definitions for ESM fine-tuning schemes.

- ESMClassifier   : LoRA + classification head (Scheme 1)
- SiameseESM      : LoRA + pair-wise difference head (Scheme 2)
- MultiTaskESM    : LoRA + classification + location + projection heads (Scheme 5)

All models apply LoRA to ESM2's query/value attention matrices via peft.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType


LORA_DEFAULTS = dict(
    r=16,
    lora_alpha=32,
    target_modules=["query", "value"],
    lora_dropout=0.1,
    bias="none",
)


def _load_esm_with_lora(model_path, lora_cfg=None):
    """Load ESM2 base model and wrap with LoRA."""
    base = AutoModel.from_pretrained(model_path)
    cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        **(lora_cfg or LORA_DEFAULTS),
    )
    return get_peft_model(base, cfg)


class _ClassificationHead(nn.Module):
    def __init__(self, hidden=1280, mid=256, num_classes=3, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, mid),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mid, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class ESMClassifier(nn.Module):
    """
    Scheme 1 Baseline: LoRA-tuned ESM2 + 3-class head.
    Input : tokenized sequence (input_ids, attention_mask)
    Output: logits [B, num_classes]
    """

    def __init__(self, model_path, num_classes=3, hidden=1280,
                 lora_cfg=None, dropout=0.3):
        super().__init__()
        self.esm = _load_esm_with_lora(model_path, lora_cfg)
        self.head = _ClassificationHead(hidden, 256, num_classes, dropout)

    def forward(self, input_ids, attention_mask):
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # [CLS] token
        return self.head(cls)

    def print_trainable(self):
        self.esm.print_trainable_parameters()


class SiameseESM(nn.Module):
    """
    Scheme 2: Shared LoRA-ESM encoder; classify mutation effect from
    [e_wt ; e_mut ; delta ; e_wt * e_mut].
    Output: logits for is_misloc (binary) + 3-class label
    """

    def __init__(self, model_path, num_classes=3, hidden=1280,
                 lora_cfg=None, dropout=0.3):
        super().__init__()
        self.esm = _load_esm_with_lora(model_path, lora_cfg)
        in_dim = hidden * 4
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def _encode(self, input_ids, attention_mask):
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]  # [B, H]

    def forward(self, wt_input_ids, wt_attention_mask,
                mut_input_ids, mut_attention_mask):
        e_wt = self._encode(wt_input_ids, wt_attention_mask)
        e_mut = self._encode(mut_input_ids, mut_attention_mask)
        delta = e_mut - e_wt
        fused = torch.cat([e_wt, e_mut, delta, e_wt * e_mut], dim=-1)
        return self.head(fused)


class MultiTaskESM(nn.Module):
    """
    Scheme 5: LoRA-ESM2 with three heads:
      - cls_head      : 3-class mislocalization classifier
      - loc_head      : organelle location classifier (8 classes)
      - proj_head     : L2-normalized projection for SupCon loss
    """

    def __init__(self, model_path, num_classes=3, num_locations=8,
                 hidden=1280, proj_dim=256, lora_cfg=None, dropout=0.3):
        super().__init__()
        self.esm = _load_esm_with_lora(model_path, lora_cfg)

        self.shared = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),       # dropout for cls/loc heads
        )
        self.cls_head = nn.Linear(proj_dim, num_classes)
        self.loc_head = nn.Linear(proj_dim, num_locations)

        # Independent dropout for the contrastive projection head
        self.proj_drop = nn.Dropout(dropout)
        self.proj_head = nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, 128),
        )

    def forward(self, input_ids, attention_mask):
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]    # [B, H]

        # LayerNorm + linear + ReLU (no dropout yet)
        ln = self.shared[0](cls)
        h = self.shared[2](self.shared[1](ln))  # ReLU(linear(LN(cls)))

        # Classification and location heads share one dropout instance
        feat = self.shared[3](h)
        cls_logits = self.cls_head(feat)
        loc_logits = self.loc_head(feat)

        # Contrastive projection uses its own dropout
        proj = F.normalize(self.proj_head(self.proj_drop(h)), dim=-1)  # [B, 128]
        return cls_logits, loc_logits, proj

    def print_trainable(self):
        self.esm.print_trainable_parameters()


def build_model(scheme, model_path, **kwargs):
    """Factory: scheme in {'baseline', 'siamese', 'multitask'}."""
    if scheme == "baseline":
        return ESMClassifier(model_path, **kwargs)
    elif scheme == "siamese":
        return SiameseESM(model_path, **kwargs)
    elif scheme == "multitask":
        return MultiTaskESM(model_path, **kwargs)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")


def load_tokenizer(model_path):
    return AutoTokenizer.from_pretrained(model_path)


# ---------------------------------------------------------------------------
# Twin / Siamese model for WT-Mut pair binary classification
# ---------------------------------------------------------------------------

class ESMTwinMislocModel(nn.Module):
    """
    Shared-weight twin ESM2 encoder for WT-Mut pair binary classification
    (misloc0 vs misloc1).

    Architecture:
        1. Same ESM2+LoRA encoder encodes WT and Mut independently.
        2. Pool each sequence to a fixed-length vector (configurable).
        3. Build a pair representation (configurable composition).
        4. MLP head → 2-class logits.

    pooling_mode options:
        "cls"  : first token [CLS] representation  (default, fast)
        "mean" : mean of non-padding token representations

    pair_repr options:
        "diff_only" : h_mut - h_wt                              → head_in = H
        "concat4"   : [h_wt, h_mut, diff, prod]                 → head_in = 4H
        "concat5"   : [h_wt, h_mut, diff, abs_diff, prod]       → head_in = 5H

    The encode_pair() method is intentionally public so training can dump
    pair embeddings for prototype/kNN evaluation without a forward through
    the classification head.
    """

    REPR_DIMS = {"diff_only": 1, "concat4": 4, "concat5": 5}

    def __init__(
        self,
        model_path,
        num_classes=2,
        hidden=1280,
        pooling_mode="cls",
        pair_repr="concat4",
        lora_cfg=None,
        dropout=0.3,
        mid_dim=256,
    ):
        super().__init__()
        assert pooling_mode in ("cls", "mean"), f"Unknown pooling_mode: {pooling_mode}"
        assert pair_repr in self.REPR_DIMS,     f"Unknown pair_repr: {pair_repr}"

        self.pooling_mode = pooling_mode
        self.pair_repr    = pair_repr
        self.hidden       = hidden

        self.esm  = _load_esm_with_lora(model_path, lora_cfg)
        head_in   = hidden * self.REPR_DIMS[pair_repr]
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, num_classes),
        )

    # ------------------------------------------------------------------
    def _pool(self, out, attention_mask):
        """Pool ESM last_hidden_state → [B, hidden]."""
        if self.pooling_mode == "cls":
            return out.last_hidden_state[:, 0, :]
        # mean pooling over non-pad tokens
        h   = out.last_hidden_state                        # [B, T, H]
        msk = attention_mask.unsqueeze(-1).float()         # [B, T, 1]
        return (h * msk).sum(1) / msk.sum(1).clamp(min=1e-8)

    def _encode(self, input_ids, attention_mask):
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        return self._pool(out, attention_mask)              # [B, H]

    # ------------------------------------------------------------------
    def encode_pair(self, wt_input_ids, wt_attention_mask,
                    mut_input_ids, mut_attention_mask):
        """
        Encode WT and Mut, return (h_wt, h_mut, pair_repr).
        pair_repr is the vector that feeds the classification head —
        useful for embedding-based evaluation without the head.
        """
        h_wt  = self._encode(wt_input_ids,  wt_attention_mask)   # [B, H]
        h_mut = self._encode(mut_input_ids, mut_attention_mask)   # [B, H]

        diff     = h_mut - h_wt
        abs_diff = diff.abs()
        prod     = h_wt * h_mut

        if self.pair_repr == "diff_only":
            pair = diff
        elif self.pair_repr == "concat4":
            pair = torch.cat([h_wt, h_mut, diff, prod], dim=-1)
        else:  # concat5
            pair = torch.cat([h_wt, h_mut, diff, abs_diff, prod], dim=-1)

        return h_wt, h_mut, pair

    # ------------------------------------------------------------------
    def forward(self, wt_input_ids, wt_attention_mask,
                mut_input_ids, mut_attention_mask):
        """
        Returns:
            logits    : [B, 2]
            pair_repr : [B, D]  (for optional SupCon / embedding dump)
        """
        _, _, pair = self.encode_pair(
            wt_input_ids, wt_attention_mask,
            mut_input_ids, mut_attention_mask,
        )
        return self.head(pair), pair

    def print_trainable(self):
        self.esm.print_trainable_parameters()

