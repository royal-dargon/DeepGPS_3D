from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from image_ppi.model import ProteinImageEncoder, ProteinSequenceEncoder, _FeatureTower


FUSION_ARCH_PAIR_GATE = "pair_gate"
FUSION_ARCH_PROTEIN_CROSS_ATTENTION = "protein_cross_attention"


def make_pair_classifier(pair_hidden_dim: int = 256, dropout: float = 0.25) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(pair_hidden_dim),
        nn.Linear(pair_hidden_dim, pair_hidden_dim // 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(pair_hidden_dim // 2, 1),
    )


def _checkpoint_state(checkpoint: str | Path | dict[str, Any]) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, (str, Path)):
        obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
    else:
        obj = checkpoint
    state = obj.get("model", obj)
    if not isinstance(state, dict):
        raise TypeError("checkpoint does not contain a state dict")
    return state


def _strip_prefix(state: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


def _load_prefixed(module: nn.Module, state: dict[str, torch.Tensor], prefix: str, label: str) -> dict[str, Any]:
    sub_state = _strip_prefix(state, prefix)
    if not sub_state:
        raise KeyError(f"No keys with prefix {prefix!r} found for {label}")
    result = module.load_state_dict(sub_state, strict=True)
    return {
        "label": label,
        "prefix": prefix,
        "loaded_keys": len(sub_state),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
    }


class StagedFusionPPIPredictor(nn.Module):
    """PPI predictor with pretrained unimodal towers and a trainable late fusion head."""

    def __init__(
        self,
        image_base_channels: int = 12,
        image_embedding_dim: int = 128,
        sequence_input_dim: int = 1280,
        sequence_hidden_dim: int = 512,
        pair_hidden_dim: int = 256,
        dropout: float = 0.25,
        modality_dropout: float = 0.15,
    ):
        super().__init__()
        self.pair_hidden_dim = int(pair_hidden_dim)
        self.modality_dropout = float(modality_dropout)

        self.image_tower = _FeatureTower(
            ProteinImageEncoder(image_base_channels, image_embedding_dim, dropout=dropout),
            image_embedding_dim,
            pair_hidden_dim,
            dropout,
        )
        self.sequence_tower = _FeatureTower(
            ProteinSequenceEncoder(sequence_input_dim, sequence_hidden_dim, image_embedding_dim, dropout=dropout),
            image_embedding_dim,
            pair_hidden_dim,
            dropout,
        )
        self.image_classifier = make_pair_classifier(pair_hidden_dim, dropout=dropout)
        self.sequence_classifier = make_pair_classifier(pair_hidden_dim, dropout=dropout)

        interaction_dim = pair_hidden_dim * 4
        self.gate = nn.Sequential(
            nn.LayerNorm(interaction_dim),
            nn.Linear(interaction_dim, pair_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim, pair_hidden_dim),
            nn.Sigmoid(),
        )
        self.residual = nn.Sequential(
            nn.LayerNorm(interaction_dim),
            nn.Linear(interaction_dim, pair_hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim * 2, pair_hidden_dim),
            nn.Dropout(dropout),
        )
        self.fused_norm = nn.LayerNorm(pair_hidden_dim)
        self.final_head = nn.Sequential(
            nn.LayerNorm(pair_hidden_dim + 2),
            nn.Linear(pair_hidden_dim + 2, pair_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim, pair_hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim // 2, 1),
        )

    @staticmethod
    def interaction_features(img_feat: torch.Tensor, seq_feat: torch.Tensor) -> torch.Tensor:
        return torch.cat([img_feat, seq_feat, torch.abs(img_feat - seq_feat), img_feat * seq_feat], dim=-1)

    def _apply_modality_dropout(
        self,
        img_feat: torch.Tensor,
        seq_feat: torch.Tensor,
        img_logit: torch.Tensor,
        seq_logit: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.training or self.modality_dropout <= 0.0:
            return img_feat, seq_feat, img_logit, seq_logit
        p = min(max(self.modality_dropout, 0.0), 0.95)
        batch = img_feat.shape[0]
        device = img_feat.device
        drop_img = torch.rand(batch, device=device) < p
        drop_seq = torch.rand(batch, device=device) < p
        both = drop_img & drop_seq
        if bool(both.any()):
            # Keep sequence as the stable anchor when both masks fire.
            drop_seq = drop_seq & ~both
        img_mask = (~drop_img).to(img_feat.dtype).unsqueeze(-1)
        seq_mask = (~drop_seq).to(seq_feat.dtype).unsqueeze(-1)
        return (
            img_feat * img_mask,
            seq_feat * seq_mask,
            img_logit * img_mask.squeeze(-1),
            seq_logit * seq_mask.squeeze(-1),
        )

    def fuse(self, img_feat: torch.Tensor, seq_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        interaction = self.interaction_features(img_feat, seq_feat)
        gate = self.gate(interaction)
        residual = self.residual(interaction)
        fused = self.fused_norm(gate * seq_feat + (1.0 - gate) * img_feat + residual)
        return fused, gate

    def forward(
        self,
        a_volume: torch.Tensor,
        b_volume: torch.Tensor,
        a_seq: torch.Tensor,
        b_seq: torch.Tensor,
        return_aux: bool = False,
    ):
        img_feat = self.image_tower(a_volume, b_volume)
        seq_feat = self.sequence_tower(a_seq, b_seq)
        img_logit = self.image_classifier(img_feat).squeeze(-1)
        seq_logit = self.sequence_classifier(seq_feat).squeeze(-1)

        fusion_img, fusion_seq, stacked_img_logit, stacked_seq_logit = self._apply_modality_dropout(
            img_feat,
            seq_feat,
            img_logit,
            seq_logit,
        )
        fused, gate = self.fuse(fusion_img, fusion_seq)
        final_input = torch.cat([fused, stacked_img_logit.unsqueeze(-1), stacked_seq_logit.unsqueeze(-1)], dim=-1)
        final_logit = self.final_head(final_input).squeeze(-1)
        if not return_aux:
            return final_logit
        return {
            "logit": final_logit,
            "logit_img": img_logit,
            "logit_seq": seq_logit,
            "img_feat": img_feat,
            "seq_feat": seq_feat,
            "fused_feat": fused,
            "gate": gate,
        }

    def load_unimodal_checkpoints(
        self,
        image_checkpoint: str | Path | dict[str, Any],
        sequence_checkpoint: str | Path | dict[str, Any],
    ) -> list[dict[str, Any]]:
        image_state = _checkpoint_state(image_checkpoint)
        sequence_state = _checkpoint_state(sequence_checkpoint)
        report = [
            _load_prefixed(self.image_tower, image_state, "image_tower.", "image_tower"),
            _load_prefixed(self.image_classifier, image_state, "classifier.", "image_classifier"),
            _load_prefixed(self.sequence_tower, sequence_state, "sequence_tower.", "sequence_tower"),
            _load_prefixed(self.sequence_classifier, sequence_state, "classifier.", "sequence_classifier"),
        ]
        return report

    @staticmethod
    def _set_trainable(module: nn.Module, trainable: bool) -> None:
        for param in module.parameters():
            param.requires_grad = bool(trainable)

    def configure_stage(self, stage: str) -> None:
        stage = str(stage)
        self._set_trainable(self, False)
        if stage == "stage1":
            for module in [self.gate, self.residual, self.fused_norm, self.final_head]:
                self._set_trainable(module, True)
        elif stage == "stage2":
            for module in [self.image_tower.project, self.sequence_tower.project, self.gate, self.residual, self.fused_norm, self.final_head]:
                self._set_trainable(module, True)
        elif stage == "all":
            self._set_trainable(self, True)
        else:
            raise ValueError(f"Unsupported stage: {stage!r}")

    def parameter_groups(self, stage: str, lr_fusion: float, lr_projector: float | None = None) -> list[dict[str, Any]]:
        stage = str(stage)
        if stage == "stage1":
            params = [p for p in self.parameters() if p.requires_grad]
            return [{"params": params, "lr": float(lr_fusion)}]
        if stage == "stage2":
            fusion_modules = [self.gate, self.residual, self.fused_norm, self.final_head]
            fusion_params = [p for module in fusion_modules for p in module.parameters() if p.requires_grad]
            projector_params = [
                p
                for module in [self.image_tower.project, self.sequence_tower.project]
                for p in module.parameters()
                if p.requires_grad
            ]
            groups: list[dict[str, Any]] = []
            if projector_params:
                groups.append({"params": projector_params, "lr": float(lr_projector if lr_projector is not None else lr_fusion)})
            if fusion_params:
                groups.append({"params": fusion_params, "lr": float(lr_fusion)})
            return groups
        params = [p for p in self.parameters() if p.requires_grad]
        return [{"params": params, "lr": float(lr_fusion)}]



class ProteinCrossAttentionBlock(nn.Module):
    """A small transformer block over the image and sequence tokens of one protein."""

    def __init__(self, dim: int = 128, num_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"protein_fusion_dim={dim} must be divisible by protein_fusion_heads={num_heads}")
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.ln1(tokens + attn_out)
        return self.ln2(tokens + self.ffn(tokens))


class ProteinCrossAttentionFusion(nn.Module):
    """Fuse image and sequence embeddings before pair-level pooling."""

    def __init__(self, dim: int = 128, num_heads: int = 4, num_layers: int = 1, dropout: float = 0.25):
        super().__init__()
        self.blocks = nn.ModuleList(
            [ProteinCrossAttentionBlock(dim, num_heads=num_heads, dropout=dropout) for _ in range(int(num_layers))]
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(dim * 4),
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(dim)

    @staticmethod
    def interaction_features(img_feat: torch.Tensor, seq_feat: torch.Tensor) -> torch.Tensor:
        return torch.cat([img_feat, seq_feat, torch.abs(img_feat - seq_feat), img_feat * seq_feat], dim=-1)

    def forward(self, img_feat: torch.Tensor, seq_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.stack([img_feat, seq_feat], dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        img_token, seq_token = tokens[:, 0], tokens[:, 1]
        gate = self.gate(self.interaction_features(img_token, seq_token))
        fused = self.norm(gate * seq_token + (1.0 - gate) * img_token)
        return fused, gate


class ProteinCrossAttentionStagedFusionPPIPredictor(nn.Module):
    """Protein-level cross-attention staged fusion.

    This model preserves pretrained unimodal pair predictors as anchors, but
    lets image and sequence interact at the single-protein level before the
    symmetric A/B pair pooling step.
    """

    def __init__(
        self,
        image_base_channels: int = 12,
        image_embedding_dim: int = 128,
        sequence_input_dim: int = 1280,
        sequence_hidden_dim: int = 512,
        pair_hidden_dim: int = 256,
        dropout: float = 0.25,
        modality_dropout: float = 0.15,
        protein_fusion_dim: int = 128,
        protein_fusion_heads: int = 4,
        protein_fusion_layers: int = 1,
    ):
        super().__init__()
        self.pair_hidden_dim = int(pair_hidden_dim)
        self.image_embedding_dim = int(image_embedding_dim)
        self.protein_fusion_dim = int(protein_fusion_dim)
        self.modality_dropout = float(modality_dropout)

        self.image_tower = _FeatureTower(
            ProteinImageEncoder(image_base_channels, image_embedding_dim, dropout=dropout),
            image_embedding_dim,
            pair_hidden_dim,
            dropout,
        )
        self.sequence_tower = _FeatureTower(
            ProteinSequenceEncoder(sequence_input_dim, sequence_hidden_dim, image_embedding_dim, dropout=dropout),
            image_embedding_dim,
            pair_hidden_dim,
            dropout,
        )
        self.image_classifier = make_pair_classifier(pair_hidden_dim, dropout=dropout)
        self.sequence_classifier = make_pair_classifier(pair_hidden_dim, dropout=dropout)

        self.image_protein_project = (
            nn.Identity()
            if image_embedding_dim == protein_fusion_dim
            else nn.Sequential(nn.LayerNorm(image_embedding_dim), nn.Linear(image_embedding_dim, protein_fusion_dim))
        )
        self.sequence_protein_project = (
            nn.Identity()
            if image_embedding_dim == protein_fusion_dim
            else nn.Sequential(nn.LayerNorm(image_embedding_dim), nn.Linear(image_embedding_dim, protein_fusion_dim))
        )
        self.protein_fusion = ProteinCrossAttentionFusion(
            protein_fusion_dim,
            num_heads=protein_fusion_heads,
            num_layers=protein_fusion_layers,
            dropout=dropout,
        )
        self.cross_pair_project = nn.Sequential(
            nn.LayerNorm(protein_fusion_dim * 3),
            nn.Linear(protein_fusion_dim * 3, pair_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        final_dim = pair_hidden_dim * 5 + 2
        self.final_head = nn.Sequential(
            nn.LayerNorm(final_dim),
            nn.Linear(final_dim, pair_hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim * 2, pair_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim, 1),
        )

    @staticmethod
    def interaction_features(img_feat: torch.Tensor, seq_feat: torch.Tensor) -> torch.Tensor:
        return torch.cat([img_feat, seq_feat, torch.abs(img_feat - seq_feat), img_feat * seq_feat], dim=-1)

    @staticmethod
    def pair_features(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _FeatureTower.pair_features(a, b)

    def _modality_masks(self, batch: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training or self.modality_dropout <= 0.0:
            one = torch.ones(batch, 1, device=device, dtype=dtype)
            return one, one
        p = min(max(self.modality_dropout, 0.0), 0.95)
        drop_img = torch.rand(batch, device=device) < p
        drop_seq = torch.rand(batch, device=device) < p
        both = drop_img & drop_seq
        if bool(both.any()):
            # Keep sequence as the stable anchor when both masks fire.
            drop_seq = drop_seq & ~both
        img_mask = (~drop_img).to(dtype).unsqueeze(-1)
        seq_mask = (~drop_seq).to(dtype).unsqueeze(-1)
        return img_mask, seq_mask

    def _encode_unimodal_pair(
        self,
        a_volume: torch.Tensor,
        b_volume: torch.Tensor,
        a_seq: torch.Tensor,
        b_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        img_a = self.image_tower.encoder(a_volume)
        img_b = self.image_tower.encoder(b_volume)
        seq_a = self.sequence_tower.encoder(a_seq)
        seq_b = self.sequence_tower.encoder(b_seq)
        img_feat = self.image_tower.project(self.pair_features(img_a, img_b))
        seq_feat = self.sequence_tower.project(self.pair_features(seq_a, seq_b))
        return img_a, img_b, seq_a, seq_b, img_feat, seq_feat

    def forward(
        self,
        a_volume: torch.Tensor,
        b_volume: torch.Tensor,
        a_seq: torch.Tensor,
        b_seq: torch.Tensor,
        return_aux: bool = False,
    ):
        img_a, img_b, seq_a, seq_b, img_feat, seq_feat = self._encode_unimodal_pair(
            a_volume,
            b_volume,
            a_seq,
            b_seq,
        )
        img_logit = self.image_classifier(img_feat).squeeze(-1)
        seq_logit = self.sequence_classifier(seq_feat).squeeze(-1)

        img_mask, seq_mask = self._modality_masks(img_feat.shape[0], img_feat.device, img_feat.dtype)
        fusion_img_a = self.image_protein_project(img_a * img_mask)
        fusion_img_b = self.image_protein_project(img_b * img_mask)
        fusion_seq_a = self.sequence_protein_project(seq_a * seq_mask)
        fusion_seq_b = self.sequence_protein_project(seq_b * seq_mask)
        fused_a, gate_a = self.protein_fusion(fusion_img_a, fusion_seq_a)
        fused_b, gate_b = self.protein_fusion(fusion_img_b, fusion_seq_b)
        cross_feat = self.cross_pair_project(self.pair_features(fused_a, fused_b))

        stacked_img_feat = img_feat * img_mask
        stacked_seq_feat = seq_feat * seq_mask
        stacked_img_logit = img_logit * img_mask.squeeze(-1)
        stacked_seq_logit = seq_logit * seq_mask.squeeze(-1)
        pair_interaction = self.interaction_features(stacked_img_feat, stacked_seq_feat)
        final_input = torch.cat(
            [
                cross_feat,
                pair_interaction,
                stacked_img_logit.unsqueeze(-1),
                stacked_seq_logit.unsqueeze(-1),
            ],
            dim=-1,
        )
        final_logit = self.final_head(final_input).squeeze(-1)
        if not return_aux:
            return final_logit
        return {
            "logit": final_logit,
            "logit_img": img_logit,
            "logit_seq": seq_logit,
            "img_feat": img_feat,
            "seq_feat": seq_feat,
            "fused_feat": cross_feat,
            "gate": torch.cat([gate_a, gate_b], dim=-1),
        }

    def load_unimodal_checkpoints(
        self,
        image_checkpoint: str | Path | dict[str, Any],
        sequence_checkpoint: str | Path | dict[str, Any],
    ) -> list[dict[str, Any]]:
        image_state = _checkpoint_state(image_checkpoint)
        sequence_state = _checkpoint_state(sequence_checkpoint)
        report = [
            _load_prefixed(self.image_tower, image_state, "image_tower.", "image_tower"),
            _load_prefixed(self.image_classifier, image_state, "classifier.", "image_classifier"),
            _load_prefixed(self.sequence_tower, sequence_state, "sequence_tower.", "sequence_tower"),
            _load_prefixed(self.sequence_classifier, sequence_state, "classifier.", "sequence_classifier"),
        ]
        return report

    @staticmethod
    def _set_trainable(module: nn.Module, trainable: bool) -> None:
        for param in module.parameters():
            param.requires_grad = bool(trainable)

    def fusion_modules(self) -> list[nn.Module]:
        return [
            self.image_protein_project,
            self.sequence_protein_project,
            self.protein_fusion,
            self.cross_pair_project,
            self.final_head,
        ]

    def configure_stage(self, stage: str) -> None:
        stage = str(stage)
        self._set_trainable(self, False)
        if stage == "stage1":
            for module in self.fusion_modules():
                self._set_trainable(module, True)
        elif stage == "stage2":
            for module in [self.image_tower.project, self.sequence_tower.project, *self.fusion_modules()]:
                self._set_trainable(module, True)
        elif stage == "all":
            self._set_trainable(self, True)
        else:
            raise ValueError(f"Unsupported stage: {stage!r}")

    def set_stage_train_mode(self, stage: str) -> None:
        self.train()
        if stage == "stage1":
            self.image_tower.eval()
            self.sequence_tower.eval()
            self.image_classifier.eval()
            self.sequence_classifier.eval()
            for module in self.fusion_modules():
                module.train()
        elif stage == "stage2":
            self.image_tower.encoder.eval()
            self.sequence_tower.encoder.eval()
            self.image_tower.project.train()
            self.sequence_tower.project.train()
            self.image_classifier.eval()
            self.sequence_classifier.eval()
            for module in self.fusion_modules():
                module.train()

    def parameter_groups(self, stage: str, lr_fusion: float, lr_projector: float | None = None) -> list[dict[str, Any]]:
        stage = str(stage)
        if stage == "stage2":
            projector_params = [
                p
                for module in [self.image_tower.project, self.sequence_tower.project]
                for p in module.parameters()
                if p.requires_grad
            ]
            fusion_params = [p for module in self.fusion_modules() for p in module.parameters() if p.requires_grad]
            groups: list[dict[str, Any]] = []
            if projector_params:
                groups.append({"params": projector_params, "lr": float(lr_projector if lr_projector is not None else lr_fusion)})
            if fusion_params:
                groups.append({"params": fusion_params, "lr": float(lr_fusion)})
            return groups
        params = [p for p in self.parameters() if p.requires_grad]
        return [{"params": params, "lr": float(lr_fusion)}]


def checkpoint_model_kwargs(
    image_checkpoint: str | Path,
    sequence_checkpoint: str | Path,
    dropout: float = 0.25,
    modality_dropout: float = 0.15,
    fusion_arch: str = FUSION_ARCH_PAIR_GATE,
    protein_fusion_dim: int = 128,
    protein_fusion_heads: int = 4,
    protein_fusion_layers: int = 1,
) -> dict[str, Any]:
    image_obj = torch.load(image_checkpoint, map_location="cpu", weights_only=False)
    sequence_obj = torch.load(sequence_checkpoint, map_location="cpu", weights_only=False)
    image_kwargs = dict(image_obj.get("model_kwargs", {}))
    sequence_kwargs = dict(sequence_obj.get("model_kwargs", {}))
    pair_hidden_dim = int(image_kwargs.get("pair_hidden_dim", sequence_kwargs.get("pair_hidden_dim", 256)))
    seq_pair_hidden_dim = int(sequence_kwargs.get("pair_hidden_dim", pair_hidden_dim))
    if pair_hidden_dim != seq_pair_hidden_dim:
        raise ValueError(f"pair_hidden_dim mismatch: image={pair_hidden_dim}, sequence={seq_pair_hidden_dim}")
    image_embedding_dim = int(image_kwargs.get("image_embedding_dim", sequence_kwargs.get("image_embedding_dim", 128)))
    seq_embedding_dim = int(sequence_kwargs.get("image_embedding_dim", image_embedding_dim))
    if image_embedding_dim != seq_embedding_dim:
        raise ValueError(f"image_embedding_dim mismatch: image={image_embedding_dim}, sequence={seq_embedding_dim}")
    kwargs: dict[str, Any] = {
        "image_base_channels": int(image_kwargs.get("image_base_channels", 12)),
        "image_embedding_dim": image_embedding_dim,
        "sequence_input_dim": int(sequence_kwargs.get("sequence_input_dim", 1280)),
        "sequence_hidden_dim": int(sequence_kwargs.get("sequence_hidden_dim", 512)),
        "pair_hidden_dim": pair_hidden_dim,
        "dropout": float(dropout),
        "modality_dropout": float(modality_dropout),
    }
    if fusion_arch == FUSION_ARCH_PROTEIN_CROSS_ATTENTION:
        kwargs.update(
            {
                "protein_fusion_dim": int(protein_fusion_dim),
                "protein_fusion_heads": int(protein_fusion_heads),
                "protein_fusion_layers": int(protein_fusion_layers),
            }
        )
    elif fusion_arch != FUSION_ARCH_PAIR_GATE:
        raise ValueError(f"Unsupported fusion_arch: {fusion_arch!r}")
    return kwargs


def model_name_for_arch(fusion_arch: str) -> str:
    if fusion_arch == FUSION_ARCH_PAIR_GATE:
        return "StagedFusionPPIPredictor"
    if fusion_arch == FUSION_ARCH_PROTEIN_CROSS_ATTENTION:
        return "ProteinCrossAttentionStagedFusionPPIPredictor"
    raise ValueError(f"Unsupported fusion_arch: {fusion_arch!r}")


def build_staged_fusion_model(fusion_arch: str, model_kwargs: dict[str, Any]) -> nn.Module:
    if fusion_arch == FUSION_ARCH_PAIR_GATE:
        allowed = {
            "image_base_channels",
            "image_embedding_dim",
            "sequence_input_dim",
            "sequence_hidden_dim",
            "pair_hidden_dim",
            "dropout",
            "modality_dropout",
        }
        return StagedFusionPPIPredictor(**{k: v for k, v in model_kwargs.items() if k in allowed})
    if fusion_arch == FUSION_ARCH_PROTEIN_CROSS_ATTENTION:
        return ProteinCrossAttentionStagedFusionPPIPredictor(**model_kwargs)
    raise ValueError(f"Unsupported fusion_arch: {fusion_arch!r}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable), "frozen": int(total - trainable)}
