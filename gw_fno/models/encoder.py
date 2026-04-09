"""StrainEncoder: FNO1d backbone + multi-head attention pooling → latent z.

The FNO processes the whitened 2-channel strain (H1+L1) as a function over
time, producing a feature map [B, hidden, L]. A learnable multi-head
attention pool then collapses the time axis to a fixed-size latent vector
[B, latent_dim], which the regression head maps to parameters.

Solaris is not a pip dependency — we resolve it via sys.path the same way
all Solaris demo projects do.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

# Resolve Solaris root from: gravitational-waves → research → Solaris
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SOLARIS_ROOT = _REPO_ROOT / "Solaris"
if str(_SOLARIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOLARIS_ROOT))

from solaris.models.fno import FNO  # noqa: E402

__all__ = ["StrainEncoder", "MultiHeadAttentionPool"]


class MultiHeadAttentionPool(nn.Module):
    """Collapse the time axis of a feature map via multi-head attention.

    A set of learnable query vectors attends over the time steps of the FNO
    output and produces a fixed-size summary vector, irrespective of sequence
    length.

    Args:
        embed_dim: Channel dimension of the input feature map (= FNO hidden).
        n_heads: Number of attention heads.
        latent_dim: Output dimension after pooling.  Defaults to embed_dim.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int = 8,
        latent_dim: int | None = None,
    ) -> None:
        super().__init__()

        latent_dim = latent_dim or embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        assert self.head_dim * n_heads == embed_dim, (
            f"embed_dim ({embed_dim}) must be divisible by n_heads ({n_heads})"
        )

        # Learnable query: one vector per head
        self.query = nn.Parameter(torch.randn(1, n_heads, self.head_dim))

        self.key_proj   = nn.Linear(embed_dim, embed_dim, bias=False)
        self.value_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj   = nn.Linear(embed_dim, latent_dim)

        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool a feature map over the time axis.

        Args:
            x: (B, C, L) — FNO output feature map.

        Returns:
            (B, latent_dim) pooled representation.
        """
        B, C, L = x.shape

        # Transpose to (B, L, C) for linear projections
        x_t = x.permute(0, 2, 1)   # (B, L, C)

        K = self.key_proj(x_t).view(B, L, self.n_heads, self.head_dim)   # (B, L, H, Dh)
        V = self.value_proj(x_t).view(B, L, self.n_heads, self.head_dim) # (B, L, H, Dh)

        # Expand learnable query to batch
        Q = self.query.expand(B, -1, -1)   # (B, H, Dh)

        # Attention scores: (B, H, L)
        K_t = K.permute(0, 2, 1, 3)   # (B, H, L, Dh)
        V_t = V.permute(0, 2, 1, 3)   # (B, H, L, Dh)

        scores = torch.einsum("bhd,bhld->bhl", Q, K_t) * self.scale   # (B, H, L)
        weights = scores.softmax(dim=-1)                                # (B, H, L)

        # Weighted sum over time: (B, H, Dh)
        out = torch.einsum("bhl,bhld->bhd", weights, V_t)

        # Flatten heads → (B, C) then project
        out = out.reshape(B, -1)          # (B, H*Dh = C)
        return self.out_proj(out)          # (B, latent_dim)


class StrainEncoder(nn.Module):
    """Encode whitened H1+L1 strain into a fixed-size latent vector.

    Architecture:
        FNO1d  →  MultiHeadAttentionPool  →  latent z [B, latent_dim]

    Args:
        in_channels: Number of detector channels (2 for H1+L1).
        fno_hidden: FNO hidden channel width.
        fno_layers: Number of FNO Fourier blocks.
        fno_modes: Number of retained Fourier modes.
        n_heads: Attention pool heads.
        latent_dim: Output latent vector size.
        gradient_checkpointing: Enable gradient checkpointing in FNO blocks
            to trade compute for VRAM on large inputs.
    """

    def __init__(
        self,
        in_channels: int = 2,
        fno_hidden: int = 128,
        fno_layers: int = 6,
        fno_modes: int = 64,
        n_heads: int = 8,
        latent_dim: int = 512,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()

        self.fno = FNO(
            in_channels=in_channels,
            out_channels=fno_hidden,
            hidden_channels=fno_hidden,
            n_layers=fno_layers,
            modes=fno_modes,
            dim=1,
            gradient_checkpointing=gradient_checkpointing,
        )

        self.pool = MultiHeadAttentionPool(
            embed_dim=fno_hidden,
            n_heads=n_heads,
            latent_dim=latent_dim,
        )

    def forward(self, strain: torch.Tensor) -> torch.Tensor:
        """Encode strain to a latent vector.

        Args:
            strain: (B, 2, L) whitened H1+L1 strain.

        Returns:
            (B, latent_dim) latent representation.
        """
        features = self.fno(strain)    # (B, fno_hidden, L)
        return self.pool(features)     # (B, latent_dim)
