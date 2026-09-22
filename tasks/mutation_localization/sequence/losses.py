"""
Loss functions for ESM fine-tuning schemes.

- FocalLoss      : handles class imbalance (Scheme 1 / 5)
- InfoNCELoss    : contrastive representation learning (Scheme 3 / 5)
- TripletLoss    : (anchor, positive, negative) margin loss (Scheme 4)
- MultiTaskLoss  : weighted combination of the above (Scheme 5)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Label mapping duplicated here to avoid circular/path-dependent imports
_LABEL_MAP = {"normal": 0, "mut_misloc0": 1, "mut_misloc1": 2}


class FocalLoss(nn.Module):
    """Focal Loss for multi-class classification with class weights."""

    def __init__(self, gamma=2.0, weight=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        # Register as buffer so .to(device) / .cuda() moves it automatically
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None

    def forward(self, logits, targets):
        # logits: [B, C], targets: [B]
        log_p = F.log_softmax(logits, dim=-1)
        p_t = log_p.exp().gather(1, targets.unsqueeze(1)).squeeze(1)   # [B]
        log_p_t = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)     # [B]
        focal_weight = (1 - p_t) ** self.gamma
        loss = -focal_weight * log_p_t                                  # [B]

        if self.weight is not None:
            loss = loss * self.weight[targets]

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class InfoNCELoss(nn.Module):
    """
    InfoNCE / NT-Xent contrastive loss.

    Expects normalized embeddings z1, z2 of shape [B, D] where
    (z1[i], z2[i]) are positive pairs and all other combinations are negatives.
    """

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        # z1, z2: [B, D], already L2-normalized
        B = z1.size(0)
        z = torch.cat([z1, z2], dim=0)          # [2B, D]
        sim = torch.mm(z, z.T) / self.temperature  # [2B, 2B]

        # Mask out self-similarity on the diagonal
        mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, float("-inf"))

        # Positive indices: (i, i+B) and (i+B, i)
        labels = torch.cat([
            torch.arange(B, 2 * B, device=z.device),
            torch.arange(0, B, device=z.device),
        ])
        return F.cross_entropy(sim, labels)


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al. 2020).

    Uses label information to define positives: all samples with the
    same label are positive pairs.  Negatives are all other labels.
    """

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        features : [B, D], L2-normalized
        labels   : [B], integer class indices
        """
        B = features.size(0)
        device = features.device

        eye = torch.eye(B, dtype=torch.bool, device=device)

        # Positive mask: same label, excluding self
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye  # [B, B]

        sim = torch.mm(features, features.T) / self.temperature  # [B, B]

        # Numerically stable: subtract row-max (computed over non-self entries)
        sim_for_max = sim.masked_fill(eye, float("-inf"))
        sim_max, _ = sim_for_max.max(dim=1, keepdim=True)
        sim_shifted = sim - sim_max.detach()  # [B, B]

        # Denominator: sum exp over all non-self entries (zero out diagonal in exp space)
        exp_sim = sim_shifted.exp().masked_fill(eye, 0.0)  # diagonal → 0
        log_denom = torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-8))

        # log P(j|i) for all j
        log_prob = sim_shifted - log_denom  # [B, B]

        # Average over positive pairs; mask non-positives to 0 (avoids -inf × 0 = NaN)
        n_pos = pos_mask.sum(dim=1).float().clamp(min=1)
        loss = -(log_prob.masked_fill(~pos_mask, 0.0)).sum(dim=1) / n_pos

        # Exclude anchor samples that have no positives in this batch
        has_pos = pos_mask.any(dim=1)
        if has_pos.any():
            return loss[has_pos].mean()
        return loss.mean()


class TripletLoss(nn.Module):
    """Triplet margin loss with cosine distance."""

    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        # All inputs: [B, D], L2-normalized
        d_ap = 1 - (anchor * positive).sum(dim=-1)  # cosine distance
        d_an = 1 - (anchor * negative).sum(dim=-1)
        loss = F.relu(d_ap - d_an + self.margin)
        return loss.mean()


class MultiTaskLoss(nn.Module):
    """
    Weighted combination for Scheme 5:
      total = alpha * L_cls + beta * L_contrast + gamma * L_location
    """

    def __init__(self, num_classes=3, num_locations=8,
                 cls_weight=None, temperature=0.07,
                 alpha=1.0, beta=0.5, gamma=0.3, focal_gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.cls_loss = FocalLoss(gamma=focal_gamma, weight=cls_weight)
        self.contrast_loss = SupConLoss(temperature=temperature)
        self.loc_loss = nn.CrossEntropyLoss()

    def forward(self, cls_logits, loc_logits, proj_features,
                cls_labels, loc_labels):
        """
        cls_logits    : [B, 3]
        loc_logits    : [B, 8]
        proj_features : [B, D] L2-normalized projection for contrastive
        cls_labels    : [B]
        loc_labels    : [B]
        """
        l_cls = self.cls_loss(cls_logits, cls_labels)
        l_loc = self.loc_loss(loc_logits, loc_labels)
        l_con = self.contrast_loss(proj_features, cls_labels)
        total = self.alpha * l_cls + self.beta * l_con + self.gamma * l_loc
        return total, {"cls": l_cls.item(), "contrast": l_con.item(), "loc": l_loc.item()}


def compute_class_weights(csv_path, num_classes=3, exclude_reference=False):
    """Compute inverse-frequency class weights from training split.

    By default includes reference (WT) rows: in this dataset every 'normal'
    sample IS a reference row, so excluding them would zero out the class.
    """
    import csv as _csv
    counts = [0] * num_classes
    with open(csv_path, newline="") as f:
        for r in _csv.DictReader(f):
            if r["split"] != "train":
                continue
            if exclude_reference and r["Mutation"].strip() == "reference":
                continue
            counts[_LABEL_MAP[r["Sequence_class"]]] += 1
    total = sum(counts)
    weights = [total / (num_classes * c) if c > 0 else 0.0 for c in counts]
    return torch.tensor(weights, dtype=torch.float)


def compute_pair_weights(data_dir):
    """
    Compute CrossEntropy class weights for the binary misloc0/1 task from
    the pre-built train_pairs.csv produced by build_misloc_pair_dataset.py.

    Returns:
        weight : torch.FloatTensor of shape [2]  (index=label)
        pos_weight : torch.FloatTensor scalar    (for BCEWithLogitsLoss)
    """
    import csv as _csv
    counts = [0, 0]
    with open(f"{data_dir}/train_pairs.csv", newline="") as f:
        for r in _csv.DictReader(f):
            counts[int(r["label"])] += 1
    total = sum(counts)
    weights = [total / (2 * c) if c > 0 else 0.0 for c in counts]
    pos_weight = counts[0] / max(counts[1], 1)  # label-0 count / label-1 count
    return (
        torch.tensor(weights,    dtype=torch.float),
        torch.tensor(pos_weight, dtype=torch.float),
    )

