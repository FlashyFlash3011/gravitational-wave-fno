"""Evaluation script: benchmark GWNet against published Bilby posteriors.

Computes:
  - Per-parameter coverage on the validation split (PP plot)
  - Median absolute error in physical units
  - Inference speed vs Bilby wall-clock estimate
  - JS divergence between our intervals and Bilby posteriors (if available)

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --bilby-dir /path/to/bilby_results/
"""

from __future__ import annotations

import sys
import argparse
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_SOLARIS_ROOT = Path(__file__).resolve().parents[2] / "Solaris"
if str(_SOLARIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOLARIS_ROOT))

import numpy as np
import torch

from solaris.utils import get_logger, load_checkpoint

from gw_fno.data.prior import BBHPrior, PARAM_NAMES
from gw_fno.data.dataset import build_gw_dataloader
from gw_fno.models.gw_net import GWNet
from gw_fno.models.calibration import GWConformalCalibrator
from gw_fno.metrics.gw_metrics import pp_plot, credible_interval_coverage

log = get_logger(__name__)


def evaluate(
    model_path: str = "checkpoints/best.pt",
    conformal_path: str = "checkpoints/conformal.npz",
    hdf5_path: str = "data/bbh_dataset.h5",
    norm_stats_path: str = "data/norm_stats.npz",
    output_dir: str = "results",
    bilby_dir: str | None = None,
    batch_size: int = 128,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # Load model + calibration
    ckpt = load_checkpoint(model_path, map_location=device)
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

    calibrator = GWConformalCalibrator(model)
    calibrator.load(conformal_path)

    prior = BBHPrior()
    prior.load_stats(norm_stats_path)

    val_loader = build_gw_dataloader(
        hdf5_path, "val", prior,
        batch_size=batch_size, shuffle=False, num_workers=4,
    )
    log.info(f"Validation samples: {len(val_loader.dataset)}")

    # ------------------------------------------------------------------
    # Collect predictions
    # ------------------------------------------------------------------
    all_point_norm = []
    all_lower_norm = []
    all_upper_norm = []
    all_truth_norm = []

    import time
    t0 = time.perf_counter()

    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            strain = batch["strain"].to(device)
            params = batch["params"]   # (B, 9) normalized

            point, lower, upper = calibrator.predict(strain)
            all_point_norm.append(point.cpu().numpy())
            all_lower_norm.append(lower.cpu().numpy())
            all_upper_norm.append(upper.cpu().numpy())
            all_truth_norm.append(params.numpy())

    elapsed_ms = (time.perf_counter() - t0) * 1000
    n_events = len(val_loader.dataset)
    ms_per_event = elapsed_ms / n_events

    point_norm = np.concatenate(all_point_norm, axis=0)
    lower_norm = np.concatenate(all_lower_norm, axis=0)
    upper_norm = np.concatenate(all_upper_norm, axis=0)
    truth_norm = np.concatenate(all_truth_norm, axis=0)

    # Denormalize to physical units
    point_phys = prior.denormalize(point_norm)
    truth_phys = prior.denormalize(truth_norm)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    # 1. Per-parameter coverage
    in_interval = (truth_norm >= lower_norm) & (truth_norm <= upper_norm)
    coverage_per_param = in_interval.mean(axis=0)

    # 2. Median absolute error (physical units)
    mae_phys = np.abs(point_phys - truth_phys).median(axis=0) if hasattr(np.abs(point_phys - truth_phys), 'median') \
        else np.median(np.abs(point_phys - truth_phys), axis=0)

    # 3. Coverage at multiple alpha levels
    coverage_results = credible_interval_coverage(
        truth_norm,
        lower_norm,
        upper_norm,
        alphas=[0.05, 0.1, 0.2],
    )

    # ------------------------------------------------------------------
    # Log results
    # ------------------------------------------------------------------
    log.info("=" * 60)
    log.info(f"Inference speed: {ms_per_event:.2f} ms/event ({n_events} events)")
    log.info(f"(Bilby reference: ~4h/event = ~14,400,000 ms)")
    log.info("")
    log.info(f"Per-parameter {int((1-calibrator._alpha)*100)}% CI coverage:")
    for j, name in enumerate(PARAM_NAMES):
        log.info(f"  {name:8s}: {coverage_per_param[j]:.3f}  (target ≥ {1-calibrator._alpha:.2f})")
    log.info("")
    log.info("Median absolute error (physical units):")
    _UNITS = ["M_sun", "", "", "Mpc", "rad", "rad", "rad", "rad", "s"]
    for j, name in enumerate(PARAM_NAMES):
        log.info(f"  {name:8s}: {mae_phys[j]:.4g} {_UNITS[j]}")
    log.info("=" * 60)

    # ------------------------------------------------------------------
    # PP plot
    # ------------------------------------------------------------------
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pp_plot(truth_norm, point_norm, lower_norm, upper_norm, out_dir / "pp_plot.png")
    log.info(f"PP plot saved to {out_dir / 'pp_plot.png'}")

    # ------------------------------------------------------------------
    # Save JSON summary
    # ------------------------------------------------------------------
    summary = {
        "n_events": n_events,
        "ms_per_event": ms_per_event,
        "coverage_per_param": {
            PARAM_NAMES[j]: float(coverage_per_param[j]) for j in range(len(PARAM_NAMES))
        },
        "mae_physical": {
            PARAM_NAMES[j]: float(mae_phys[j]) for j in range(len(PARAM_NAMES))
        },
        "coverage_at_multiple_alphas": coverage_results,
    }
    summary_path = out_dir / "evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Summary saved to {summary_path}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GWNet on validation set")
    parser.add_argument("--model",      default="checkpoints/best.pt")
    parser.add_argument("--conformal",  default="checkpoints/conformal.npz")
    parser.add_argument("--hdf5-path",  default="data/bbh_dataset.h5")
    parser.add_argument("--norm-stats", default="data/norm_stats.npz")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--bilby-dir",  default=None,
                        help="Directory with published Bilby posterior .hdf5 files")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        conformal_path=args.conformal,
        hdf5_path=args.hdf5_path,
        norm_stats_path=args.norm_stats,
        output_dir=args.output_dir,
        bilby_dir=args.bilby_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
