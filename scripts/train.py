"""Training script for GWNet.

Uses Hydra for config management (same pattern as plato-fno).
Reuses Solaris utilities: EarlyStopping, GradientClipper, WarmupCosineScheduler,
save_checkpoint, get_logger, relative_l2_error.

Usage:
    python scripts/train.py
    python scripts/train.py model.fno_layers=4 train.epochs=100
    python scripts/train.py data.hdf5_path=data/bbh_dataset.h5 train.amp_dtype=bf16
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_SOLARIS_ROOT = Path(__file__).resolve().parents[2] / "Solaris"
if str(_SOLARIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOLARIS_ROOT))

import torch
import torch.nn as nn
import hydra
from omegaconf import DictConfig

from solaris.utils import get_logger, save_checkpoint
from solaris.utils.training import EarlyStopping, GradientClipper, WarmupCosineScheduler
from solaris.metrics import relative_l2_error

from gw_fno.data.prior import BBHPrior
from gw_fno.data.dataset import build_gw_dataloader
from gw_fno.models.gw_net import GWNet

log = get_logger(__name__)


def _get_amp_context(amp_dtype: str, device: torch.device):
    if amp_dtype == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    if amp_dtype == "fp16":
        return torch.autocast(device_type=device.type, dtype=torch.float16)
    return torch.autocast(device_type=device.type, enabled=False)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")
    if device.type == "cuda":
        log.info(f"  GPU: {torch.cuda.get_device_name(0)}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    prior = BBHPrior()
    prior.load_stats(cfg.data.norm_stats_path)
    log.info(f"Loaded normalizer stats from {cfg.data.norm_stats_path}")

    train_loader = build_gw_dataloader(
        cfg.data.hdf5_path, "train", prior,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )
    val_loader = build_gw_dataloader(
        cfg.data.hdf5_path, "val", prior,
        batch_size=cfg.data.batch_size * 2,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )
    log.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = GWNet(
        in_channels=cfg.model.in_channels,
        fno_hidden=cfg.model.fno_hidden,
        fno_layers=cfg.model.fno_layers,
        fno_modes=cfg.model.fno_modes,
        n_heads=cfg.model.n_heads,
        latent_dim=cfg.model.latent_dim,
        n_params=cfg.model.n_params,
        gradient_checkpointing=cfg.model.gradient_checkpointing,
    ).to(device)

    log.info(f"GWNet parameters: {model.num_parameters():,}")

    # ------------------------------------------------------------------
    # Optimizer + scheduler + utilities
    # ------------------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        betas=(cfg.train.beta1, cfg.train.beta2),
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=cfg.train.warmup_epochs,
        total_epochs=cfg.train.epochs,
        base_lr=cfg.train.lr,
        min_lr=cfg.train.min_lr,
    )
    clipper = GradientClipper(max_norm=cfg.train.grad_clip)
    stopper = EarlyStopping(
        patience=cfg.train.early_stopping_patience,
        min_delta=cfg.train.early_stopping_min_delta,
        mode="min",
    )
    loss_fn = nn.MSELoss()

    ckpt_dir = Path(cfg.train.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    amp_ctx = _get_amp_context(cfg.train.amp_dtype, device)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        train_loss = 0.0
        train_rel = 0.0
        n_train = 0

        for batch in train_loader:
            strain = batch["strain"].to(device)
            params = batch["params"].to(device)
            B = strain.size(0)

            optimizer.zero_grad()
            with amp_ctx:
                preds = model(strain)
                mse = loss_fn(preds, params)
                rel = relative_l2_error(preds, params)
                loss = mse + 0.05 * rel

            loss.backward()
            clipper(model)
            optimizer.step()

            train_loss += mse.item() * B
            train_rel  += rel.item() * B
            n_train    += B

        scheduler.step()
        train_loss /= n_train
        train_rel  /= n_train

        # Validation
        model.eval()
        val_loss = 0.0
        val_rel  = 0.0
        n_val    = 0
        with torch.no_grad():
            for batch in val_loader:
                strain = batch["strain"].to(device)
                params = batch["params"].to(device)
                B = strain.size(0)
                with amp_ctx:
                    preds = model(strain)
                    val_loss += loss_fn(preds, params).item() * B
                    val_rel  += relative_l2_error(preds, params).item() * B
                n_val += B

        val_loss /= n_val
        val_rel  /= n_val

        if epoch % cfg.train.log_interval == 0 or epoch == 1:
            log.info(
                f"Epoch {epoch:4d} | "
                f"train_mse={train_loss:.4e}  train_rel={train_rel:.4e} | "
                f"val_mse={val_loss:.4e}  val_rel={val_rel:.4e}"
            )

        # Checkpoint
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(
                ckpt_dir / "best.pt",
                model, optimizer, scheduler, epoch, val_loss,
                extra={"config": dict(cfg.model), "val_rel_l2": val_rel},
            )

        save_checkpoint(
            ckpt_dir / "last.pt",
            model, optimizer, scheduler, epoch, val_loss,
        )

        if stopper.step(val_loss):
            log.info(f"Early stopping at epoch {epoch} (patience exhausted)")
            break

    log.info(f"Training complete. Best val MSE: {best_val:.4e}")
    log.info(f"Checkpoints saved to {ckpt_dir}/")


if __name__ == "__main__":
    main()
