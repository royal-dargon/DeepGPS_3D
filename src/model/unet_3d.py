"""
3D UNet model serving as the backbone of the conditional diffusion model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Optional


class SinusoidalPositionEmbeddings(nn.Module):
    """
    Sinusoidal position embeddings for timestep encoding.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        Compute the sinusoidal position embedding of the timesteps.

        Args:
            time: timestep tensor of shape [batch_size].

        Returns:
            torch.Tensor: embedding of shape [batch_size, dim].
        """
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=time.device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Block3D(nn.Module):
    """
    3D convolutional block with two conv layers, group norm, activation, and a
    residual connection.
    """
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.relu = nn.ReLU(inplace=True)

        # Residual connection
        self.residual = nn.Conv3d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        residual = self.residual(x)
        x = self.relu(self.norm1(self.conv1(x)))
        x = self.relu(self.norm2(self.conv2(x)) + residual)
        return x


class AttentionBlock3D(nn.Module):
    """
    3D self-attention block.
    """
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads

        # Multi-head self-attention
        self.mha = nn.MultiheadAttention(channels, num_heads, batch_first=True)

        # Input projection and LayerNorm
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: input tensor of shape [B, C, D, H, W].

        Returns:
            torch.Tensor: output tensor of shape [B, C, D, H, W].
        """
        b, c, d, h, w = x.shape

        # Reshape into a sequence
        x_seq = x.permute(0, 2, 3, 4, 1).reshape(b, d * h * w, c)

        # Apply attention
        x_norm = self.norm1(x_seq)
        attn_out, _ = self.mha(x_norm, x_norm, x_norm)
        x_seq = x_seq + attn_out

        # Apply the feed-forward network
        x_seq = x_seq + self.ff(self.norm2(x_seq))

        # Reshape back to the original shape
        x = x_seq.reshape(b, d, h, w, c).permute(0, 4, 1, 2, 3)

        return x


class DownBlock3D(nn.Module):
    """
    3D down-sampling block.
    """
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, use_attention: bool = False, n_heads: int = 8):
        super().__init__()
        self.block = Block3D(in_ch, out_ch)
        self.use_attention = use_attention

        if use_attention:
            self.attention = AttentionBlock3D(out_ch, num_heads=n_heads)

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, out_ch),
            nn.SiLU()
        )

        self.down = nn.MaxPool3d(2)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.block(x)

        # Add the time embedding
        time_emb = self.time_mlp(time_emb)
        time_emb = time_emb[:, :, None, None, None]  # [B, C, 1, 1, 1]
        x = x + time_emb

        if self.use_attention:
            x = self.attention(x)

        return self.down(x), x


class UpBlock3D(nn.Module):
    """
    3D up-sampling block.
    """
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, use_attention: bool = False, n_heads: int = 8):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, in_ch, kernel_size=2, stride=2)
        self.block = Block3D(in_ch + in_ch, out_ch)  # concat with skip connection after upsampling
        self.use_attention = use_attention

        if use_attention:
            self.attention = AttentionBlock3D(out_ch, num_heads=n_heads)

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, out_ch),
            nn.SiLU()
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.block(x)

        # Add the time embedding
        time_emb = self.time_mlp(time_emb)
        time_emb = time_emb[:, :, None, None, None]  # [B, C, 1, 1, 1]
        x = x + time_emb

        if self.use_attention:
            x = self.attention(x)

        return x


class SequenceConditioningModule(nn.Module):
    """
    Sequence-conditioning module that projects the sequence representation into
    the 3D feature space.
    """
    def __init__(self, sequence_dim: int, feature_dim: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(sequence_dim, feature_dim),
            nn.SiLU(),
            nn.Linear(feature_dim, feature_dim)
        )

    def forward(self, sequence_embedding: torch.Tensor, feature_shape: Tuple[int, ...]) -> torch.Tensor:
        """
        Forward pass.

        Args:
            sequence_embedding: sequence embedding of shape [B, sequence_dim].
            feature_shape: shape of the feature tensor, i.e. [B, C, D, H, W].

        Returns:
            torch.Tensor: conditioning feature of shape [B, C, D, H, W].
        """
        # Project the sequence embedding
        projected = self.projection(sequence_embedding)  # [B, feature_dim]

        # Expand to match the feature shape
        batch_size, feature_dim = projected.shape
        _, _, d, h, w = feature_shape

        return projected.view(batch_size, feature_dim, 1, 1, 1).expand(-1, -1, d, h, w)


class UNet3D(nn.Module):
    """
    3D UNet model serving as the backbone of the conditional diffusion model.
    """
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: List[int] = [32, 64, 128, 256],
        time_dim: int = 256,
        sequence_dim: int = 512,
        attention_levels: List[bool] = [False, True, True, True],
        n_heads: int = 8,
        n_res_blocks: int = 2
    ):
        """
        Initialize the 3D UNet model.

        Args:
            in_channels: number of input channels.
            out_channels: number of output channels.
            channels: channels per level.
            time_dim: time-embedding dimension.
            sequence_dim: sequence-embedding dimension.
            attention_levels: whether each level uses attention.
            n_heads: number of attention heads.
            n_res_blocks: residual blocks per level.
        """
        super().__init__()
        self.channels = channels
        self.time_dim = time_dim
        self.sequence_dim = sequence_dim

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        # Sequence-conditioning modules
        self.seq_cond_modules = nn.ModuleList()
        for ch in channels:
            self.seq_cond_modules.append(SequenceConditioningModule(sequence_dim, ch))

        # Initial convolution
        self.init_conv = nn.Conv3d(in_channels, channels[0], kernel_size=3, padding=1)

        # Down-sampling path
        self.downs = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.downs.append(DownBlock3D(
                channels[i],
                channels[i + 1],
                time_dim,
                use_attention=attention_levels[i],
                n_heads=n_heads
            ))

        # Middle (bottleneck) blocks
        mid_channels = channels[-1]
        self.mid_block1 = Block3D(mid_channels, mid_channels)
        self.mid_attn = AttentionBlock3D(mid_channels, num_heads=n_heads) if attention_levels[-1] else nn.Identity()
        self.mid_block2 = Block3D(mid_channels, mid_channels)

        # Up-sampling path
        self.ups = nn.ModuleList()
        for i in range(len(channels) - 1, 0, -1):
            self.ups.append(UpBlock3D(
                channels[i],
                channels[i - 1],
                time_dim,
                use_attention=attention_levels[i - 1],
                n_heads=n_heads
            ))

        # Output convolution
        self.out_conv = nn.Sequential(
            Block3D(channels[0], channels[0]),
            nn.Conv3d(channels[0], out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, time: torch.Tensor, sequence_embedding: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: input tensor of shape [B, C, D, H, W].
            time: timestep tensor of shape [B].
            sequence_embedding: optional sequence embedding of shape [B, sequence_dim].

        Returns:
            torch.Tensor: output tensor of shape [B, out_channels, D, H, W].
        """
        # Time embedding
        time_emb = self.time_mlp(time)

        # Initial features
        x = self.init_conv(x)

        # Down-sampling path, saving skip connections
        skips = []
        for i, down in enumerate(self.downs):
            # Add the sequence condition if present
            if sequence_embedding is not None:
                seq_cond = self.seq_cond_modules[i](sequence_embedding, x.shape)
                x = x + seq_cond

            x, skip = down(x, time_emb)
            skips.append(skip)

        # Bottleneck
        # Add the sequence condition if present
        if sequence_embedding is not None:
            seq_cond = self.seq_cond_modules[-1](sequence_embedding, x.shape)
            x = x + seq_cond

        x = self.mid_block1(x)
        x = self.mid_attn(x)
        x = self.mid_block2(x)

        # Up-sampling path using skip connections
        for i, up in enumerate(self.ups):
            # Add the sequence condition if present
            if sequence_embedding is not None:
                seq_index = len(self.downs) - i
                seq_cond = self.seq_cond_modules[seq_index](
                    sequence_embedding, x.shape)
                x = x + seq_cond

            x = up(x, skips[len(skips) - i - 1], time_emb)

        # Output layer
        return self.out_conv(x)
