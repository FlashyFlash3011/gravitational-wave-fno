"""GWNet: full model connecting StrainEncoder to a regression MLP head.

Forward pass:
    strain [B, 2, L]  →  StrainEncoder  →  z [B, latent_dim]
                      →  Regression MLP  →  params [B, N_PARAMS]
"""

from __future__ import annotations

import torch
import torch.nn as nn

from gw_fno.models.encoder import StrainEncoder
from gw_fno.data.prior import N_PARAMS

__all__ = ["GWNet", "RegressionHead"]


class RegressionHead(nn.Module):
    """MLP that maps a latent vector to normalized BBH parameters.

    Architecture: latent → 256 → 128 → N_PARAMS
    Each hidden layer is followed by LayerNorm + GELU.
    The output layer has no activation (predicts normalized values).

    Args:
        latent_dim: Input latent size (must match StrainEncoder.latent_dim).
        n_params: Number of output parameters (default: N_PARAMS = 9).
    """

    def __init__(self, latent_dim: int = 512, n_params: int = N_PARAMS) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, n_params),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Map latent → normalized parameters.

        Args:
            z: (B, latent_dim)

        Returns:
            (B, n_params) normalized parameter predictions.
        """
        return self.net(z)


class GWNet(nn.Module):
    """Full gravitational-wave parameter estimation network.

    Args:
        in_channels: Detector channels (2 for H1+L1).
        fno_hidden: FNO hidden channel width.
        fno_layers: Number of FNO Fourier blocks.
        fno_modes: Number of retained Fourier modes.
        n_heads: Attention pool heads.
        latent_dim: Latent vector size between encoder and head.
        n_params: Number of output BBH parameters.
        gradient_checkpointing: Enable gradient checkpointing in FNO.
    """

    def __init__(
        self,
        in_channels: int = 2,
        fno_hidden: int = 128,
        fno_layers: int = 6,
        fno_modes: int = 64,
        n_heads: int = 8,
        latent_dim: int = 512,
        n_params: int = N_PARAMS,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()

        self.encoder = StrainEncoder(
            in_channels=in_channels,
            fno_hidden=fno_hidden,
            fno_layers=fno_layers,
            fno_modes=fno_modes,
            n_heads=n_heads,
            latent_dim=latent_dim,
            gradient_checkpointing=gradient_checkpointing,
        )

        self.head = RegressionHead(latent_dim=latent_dim, n_params=n_params)

        # Store config for easy serialization alongside checkpoints
        self.config = {
            "in_channels": in_channels,
            "fno_hidden": fno_hidden,
            "fno_layers": fno_layers,
            "fno_modes": fno_modes,
            "n_heads": n_heads,
            "latent_dim": latent_dim,
            "n_params": n_params,
            "gradient_checkpointing": gradient_checkpointing,
        }

    def forward(self, strain: torch.Tensor) -> torch.Tensor:
        """Predict normalized BBH parameters from whitened strain.

        Args:
            strain: (B, 2, L) whitened H1+L1 strain tensor.

        Returns:
            (B, N_PARAMS) normalized parameter predictions.
        """
        z = self.encoder(strain)   # (B, latent_dim)
        return self.head(z)        # (B, n_params)

    def num_parameters(self) -> int:
        """Total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
