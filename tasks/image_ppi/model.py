from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn


Modality = Literal["image", "sequence", "multimodal"]


def _group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = _group_count(out_channels)
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ProteinImageEncoder(nn.Module):
    def __init__(self, base_channels: int = 12, embedding_dim: int = 128, dropout: float = 0.15):
        super().__init__()
        c = int(base_channels)
        self.features = nn.Sequential(
            ConvBlock3D(1, c),
            nn.MaxPool3d(2),
            ConvBlock3D(c, c * 2),
            nn.MaxPool3d(2),
            ConvBlock3D(c * 2, c * 4),
            nn.MaxPool3d(2),
            ConvBlock3D(c * 4, c * 4),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )
        self.proj = nn.Sequential(
            nn.LayerNorm(c * 4),
            nn.Linear(c * 4, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x))


class ProteinSequenceEncoder(nn.Module):
    def __init__(self, input_dim: int = 1280, hidden_dim: int = 512, embedding_dim: int = 128, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PairFeatureHead(nn.Module):
    def __init__(self, embedding_dim: int = 128, hidden_dim: int = 256, dropout: float = 0.25):
        super().__init__()
        pair_dim = embedding_dim * 3
        self.net = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    @staticmethod
    def pair_features(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([a + b, torch.abs(a - b), a * b], dim=-1)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.net(self.pair_features(a, b)).squeeze(-1)


class CrossModalFusion(nn.Module):
    def __init__(self, dim: int = 256, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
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
        self.gate = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, img_feat: torch.Tensor, seq_feat: torch.Tensor) -> torch.Tensor:
        tokens = torch.stack([img_feat, seq_feat], dim=1)
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.ln1(tokens + attn_out)
        tokens = self.ln2(tokens + self.ffn(tokens))
        img_token, seq_token = tokens[:, 0], tokens[:, 1]
        gate = self.gate(torch.cat([img_token, seq_token, torch.abs(img_token - seq_token), img_token * seq_token], dim=-1))
        return gate * img_token + (1.0 - gate) * seq_token


class _FeatureTower(nn.Module):
    def __init__(self, encoder: nn.Module, embedding_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.encoder = encoder
        self.project = nn.Sequential(
            nn.LayerNorm(embedding_dim * 3),
            nn.Linear(embedding_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    @staticmethod
    def pair_features(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([a + b, torch.abs(a - b), a * b], dim=-1)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        za = self.encoder(a)
        zb = self.encoder(b)
        return self.project(self.pair_features(za, zb))


class PPIPredictor(nn.Module):
    def __init__(
        self,
        modality: Modality = "image",
        image_base_channels: int = 12,
        image_embedding_dim: int = 128,
        sequence_input_dim: int = 1280,
        sequence_hidden_dim: int = 512,
        pair_hidden_dim: int = 256,
        dropout: float = 0.25,
        fusion_heads: int = 4,
    ):
        super().__init__()
        self.modality = modality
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
        self.fusion = CrossModalFusion(pair_hidden_dim, num_heads=fusion_heads, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.LayerNorm(pair_hidden_dim),
            nn.Linear(pair_hidden_dim, pair_hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim // 2, 1),
        )

    def forward(
        self,
        a_volume: Optional[torch.Tensor] = None,
        b_volume: Optional[torch.Tensor] = None,
        a_seq: Optional[torch.Tensor] = None,
        b_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.modality == "image":
            if a_volume is None or b_volume is None:
                raise ValueError("image modality requires a_volume and b_volume")
            feat = self.image_tower(a_volume, b_volume)
        elif self.modality == "sequence":
            if a_seq is None or b_seq is None:
                raise ValueError("sequence modality requires a_seq and b_seq")
            feat = self.sequence_tower(a_seq, b_seq)
        elif self.modality == "multimodal":
            if a_volume is None or b_volume is None or a_seq is None or b_seq is None:
                raise ValueError("multimodal modality requires both image and sequence inputs")
            img_feat = self.image_tower(a_volume, b_volume)
            seq_feat = self.sequence_tower(a_seq, b_seq)
            feat = self.fusion(img_feat, seq_feat)
        else:
            raise ValueError(f"Unsupported modality: {self.modality!r}")
        return self.classifier(feat).squeeze(-1)


def build_model(
    modality: Modality,
    image_base_channels: int = 12,
    image_embedding_dim: int = 128,
    sequence_input_dim: int = 1280,
    sequence_hidden_dim: int = 512,
    pair_hidden_dim: int = 256,
    dropout: float = 0.25,
    fusion_heads: int = 4,
) -> PPIPredictor:
    return PPIPredictor(
        modality=modality,
        image_base_channels=image_base_channels,
        image_embedding_dim=image_embedding_dim,
        sequence_input_dim=sequence_input_dim,
        sequence_hidden_dim=sequence_hidden_dim,
        pair_hidden_dim=pair_hidden_dim,
        dropout=dropout,
        fusion_heads=fusion_heads,
    )

