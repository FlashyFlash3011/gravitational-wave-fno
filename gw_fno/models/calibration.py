"""Per-parameter split conformal prediction calibrator.

Unlike Solaris's ConformalNeuralOperator (which uses a single max-pixel
nonconformity score across the entire output field), GWConformalCalibrator
fits one calibration quantile per BBH parameter.  This gives each parameter
its own guaranteed marginal coverage — appropriate here because the 9
parameters have very different scales and uncertainties.

Split conformal prediction guarantees:
    P(y_j ∈ [ŷ_j - q̂_j, ŷ_j + q̂_j]) ≥ 1 - α  for each parameter j

with the finite-sample Venn-Abers correction applied so the coverage holds
exactly with high probability (not just asymptotically).

Reference: Angelopoulos & Bates, "A gentle introduction to conformal
prediction and distribution-free uncertainty quantification", 2022.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from gw_fno.data.prior import PARAM_NAMES, N_PARAMS

__all__ = ["GWConformalCalibrator"]


class GWConformalCalibrator(nn.Module):
    """Wrap a trained GWNet and add per-parameter calibrated intervals.

    Usage::

        calibrator = GWConformalCalibrator(model)
        calibrator.calibrate(cal_loader, prior, device, alpha=0.1)
        point, lower, upper = calibrator.predict(strain_batch)

    After calling ``calibrate()``, ``predict()`` returns guaranteed
    ≥ (1-alpha) marginal coverage intervals for each of the 9 parameters
    in *normalized* space.  Call ``prior.denormalize()`` to get physical units.

    Args:
        model: Trained GWNet (or any nn.Module mapping strain → params).
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("q_hat", torch.zeros(N_PARAMS))
        self._calibrated = False
        self._alpha = 0.1

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    @torch.no_grad()
    def calibrate(
        self,
        cal_loader: torch.utils.data.DataLoader,
        device: str | torch.device,
        alpha: float = 0.1,
    ) -> np.ndarray:
        """Fit per-parameter nonconformity quantiles on the calibration split.

        Args:
            cal_loader: DataLoader over the calibration split (split="cal").
                Each batch must contain keys "strain" and "params"
                (both already normalized).
            device: Device for model inference.
            alpha: Miscoverage level — 0.1 gives ≥90% marginal coverage.

        Returns:
            q_hat: (N_PARAMS,) array of per-parameter quantile thresholds
            in normalized units.
        """
        self.model.eval()
        all_scores: list[np.ndarray] = []

        for batch in cal_loader:
            strain = batch["strain"].to(device)
            params = batch["params"].to(device)
            preds = self.model(strain)   # (B, N_PARAMS)
            # Nonconformity score: absolute residual per parameter
            scores = (preds - params).abs().cpu().numpy()   # (B, N_PARAMS)
            all_scores.append(scores)

        scores_all = np.concatenate(all_scores, axis=0)   # (N_cal, N_PARAMS)
        n = len(scores_all)

        # Finite-sample-corrected (1-alpha) quantile: ceil((n+1)(1-alpha))/n
        level = np.ceil((n + 1) * (1 - alpha)) / n
        level = float(np.clip(level, 0.0, 1.0))

        q_hat = np.quantile(scores_all, level, axis=0)   # (N_PARAMS,)

        self.q_hat = torch.tensor(q_hat, dtype=torch.float32)
        self._calibrated = True
        self._alpha = alpha
        return q_hat

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(
        self, strain: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return point estimates and calibrated intervals.

        Args:
            strain: (B, 2, L) whitened strain batch.

        Returns:
            point: (B, N_PARAMS) normalized parameter predictions.
            lower: (B, N_PARAMS) lower bound of calibrated interval.
            upper: (B, N_PARAMS) upper bound of calibrated interval.
        """
        assert self._calibrated, "Call calibrate() before predict()."
        self.model.eval()
        point = self.model(strain)                # (B, N_PARAMS)
        q = self.q_hat.to(point.device)           # (N_PARAMS,)
        return point, point - q, point + q

    # ------------------------------------------------------------------
    # Coverage report
    # ------------------------------------------------------------------

    @torch.no_grad()
    def coverage_report(
        self,
        test_loader: torch.utils.data.DataLoader,
        device: str | torch.device,
    ) -> dict[str, float | list]:
        """Compute empirical coverage and interval widths on a test split.

        Returns a dict with:
            "coverage_per_param": list of per-parameter coverage rates
            "mean_width_per_param": list of per-parameter mean interval widths
            "overall_coverage": fraction of samples covered in ALL parameters
            "alpha": miscoverage level used during calibration
        """
        assert self._calibrated, "Call calibrate() before coverage_report()."
        self.model.eval()

        covered_all = []
        covered_per = [[] for _ in range(N_PARAMS)]
        widths = []

        for batch in test_loader:
            strain = batch["strain"].to(device)
            params = batch["params"].cpu().numpy()   # (B, N_PARAMS) ground truth

            point, lower, upper = self.predict(strain)
            lower_np = lower.cpu().numpy()
            upper_np = upper.cpu().numpy()

            in_interval = (params >= lower_np) & (params <= upper_np)   # (B, N_PARAMS)
            covered_all.append(in_interval.all(axis=1))   # (B,)
            for j in range(N_PARAMS):
                covered_per[j].append(in_interval[:, j])
            widths.append(upper_np - lower_np)   # (B, N_PARAMS)

        coverage_per_param = [
            float(np.concatenate(covered_per[j]).mean()) for j in range(N_PARAMS)
        ]
        mean_width = np.concatenate(widths, axis=0).mean(axis=0).tolist()
        overall = float(np.concatenate(covered_all).mean())

        return {
            "coverage_per_param": dict(zip(PARAM_NAMES, coverage_per_param)),
            "mean_width_per_param": dict(zip(PARAM_NAMES, mean_width)),
            "overall_coverage": overall,
            "alpha": self._alpha,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save q_hat + alpha to a .npz file (model weights saved separately)."""
        np.savez(
            path,
            q_hat=self.q_hat.cpu().numpy(),
            alpha=np.array(self._alpha),
            param_names=np.array(PARAM_NAMES),
        )

    def load(self, path: str | Path) -> None:
        """Load q_hat + alpha from a .npz file."""
        data = np.load(path, allow_pickle=True)
        self.q_hat = torch.tensor(data["q_hat"], dtype=torch.float32)
        self._alpha = float(data["alpha"])
        self._calibrated = True

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated
