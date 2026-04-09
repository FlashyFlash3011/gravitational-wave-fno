"""Fit GWConformalCalibrator on the calibration split and save q_hat.

Loads the best model checkpoint produced by train.py, runs inference on
the calibration split, and saves per-parameter quantile thresholds.

Usage:
    python scripts/calibrate.py
    python scripts/calibrate.py --alpha 0.05 --checkpoint checkpoints/best.pt
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_SOLARIS_ROOT = Path(__file__).resolve().parents[2] / "Solaris"
if str(_SOLARIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOLARIS_ROOT))

import json
import torch

from solaris.utils import get_logger, load_checkpoint

from gw_fno.data.prior import BBHPrior
from gw_fno.data.dataset import build_gw_dataloader
from gw_fno.models.gw_net import GWNet
from gw_fno.models.calibration import GWConformalCalibrator

log = get_logger(__name__)


def calibrate(
    checkpoint: str = "checkpoints/best.pt",
    hdf5_path: str = "data/bbh_dataset.h5",
    norm_stats_path: str = "data/norm_stats.npz",
    alpha: float = 0.1,
    batch_size: int = 128,
    output: str = "checkpoints/conformal.npz",
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # Load model
    ckpt = load_checkpoint(checkpoint, map_location=device)
    cfg = ckpt.get("extra", {}).get("config", {})

    model = GWNet(
        in_channels=cfg.get("in_channels", 2),
        fno_hidden=cfg.get("fno_hidden", 128),
        fno_layers=cfg.get("fno_layers", 6),
        fno_modes=cfg.get("fno_modes", 64),
        n_heads=cfg.get("n_heads", 8),
        latent_dim=cfg.get("latent_dim", 512),
        n_params=cfg.get("n_params", 9),
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    log.info(f"Loaded model from {checkpoint} (epoch {ckpt.get('epoch', '?')})")

    # Load data
    prior = BBHPrior()
    prior.load_stats(norm_stats_path)

    cal_loader = build_gw_dataloader(
        hdf5_path, "cal", prior,
        batch_size=batch_size, shuffle=False, num_workers=4,
    )
    log.info(f"Calibration set: {len(cal_loader.dataset)} samples")

    # Calibrate
    calibrator = GWConformalCalibrator(model)
    q_hat = calibrator.calibrate(cal_loader, device=device, alpha=alpha)

    log.info(f"Per-parameter q_hat (alpha={alpha}):")
    from gw_fno.data.prior import PARAM_NAMES
    for name, q in zip(PARAM_NAMES, q_hat):
        log.info(f"  {name:8s}: {q:.6f}")

    # Coverage report on validation split
    val_loader = build_gw_dataloader(
        hdf5_path, "val", prior,
        batch_size=batch_size, shuffle=False, num_workers=4,
    )
    report = calibrator.coverage_report(val_loader, device=device)
    log.info("Coverage on validation split:")
    for name, cov in report["coverage_per_param"].items():
        log.info(f"  {name:8s}: {cov:.3f}")
    log.info(f"  Overall (all params): {report['overall_coverage']:.3f}")

    # Save
    calibrator.save(output)
    log.info(f"Saved conformal state to {output}")

    report_path = Path(output).with_suffix(".json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"Saved coverage report to {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate GWConformalCalibrator")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--hdf5-path", default="data/bbh_dataset.h5")
    parser.add_argument("--norm-stats", default="data/norm_stats.npz")
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Miscoverage level (0.1 → 90%% guaranteed coverage)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", default="checkpoints/conformal.npz")
    args = parser.parse_args()

    calibrate(
        checkpoint=args.checkpoint,
        hdf5_path=args.hdf5_path,
        norm_stats_path=args.norm_stats,
        alpha=args.alpha,
        batch_size=args.batch_size,
        output=args.output,
    )


if __name__ == "__main__":
    main()
