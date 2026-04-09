"""Tests for GWConformalCalibrator."""

import tempfile
from pathlib import Path

import numpy as np
import torch
import pytest

from gw_fno.models.gw_net import GWNet
from gw_fno.models.calibration import GWConformalCalibrator
from gw_fno.data.prior import N_PARAMS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_loader(n: int = 80, batch_size: int = 16) -> torch.utils.data.DataLoader:
    """DataLoader returning random strain + params tensors (normalized scale)."""
    strain = torch.randn(n, 2, 256)
    params = torch.randn(n, N_PARAMS)
    ds = torch.utils.data.TensorDataset(strain, params)

    # Wrap so each batch returns dict keys expected by calibrator
    class DictDataset(torch.utils.data.Dataset):
        def __init__(self, strain, params):
            self.strain = strain
            self.params = params

        def __len__(self):
            return len(self.strain)

        def __getitem__(self, i):
            return {"strain": self.strain[i], "params": self.params[i]}

    return torch.utils.data.DataLoader(
        DictDataset(strain, params), batch_size=batch_size, shuffle=False
    )


def _small_model():
    return GWNet(
        in_channels=2, fno_hidden=8, fno_layers=1, fno_modes=4,
        n_heads=2, latent_dim=16, n_params=N_PARAMS,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGWConformalCalibrator:
    def test_not_calibrated_initially(self):
        cal = GWConformalCalibrator(_small_model())
        assert not cal.is_calibrated

    def test_predict_raises_before_calibration(self):
        cal = GWConformalCalibrator(_small_model())
        with pytest.raises(AssertionError, match="calibrate"):
            cal.predict(torch.randn(2, 2, 256))

    def test_calibrate_returns_q_hat_shape(self):
        cal = GWConformalCalibrator(_small_model())
        loader = _make_fake_loader()
        q_hat = cal.calibrate(loader, device="cpu", alpha=0.1)
        assert q_hat.shape == (N_PARAMS,)
        assert np.all(q_hat >= 0)

    def test_is_calibrated_after_calibrate(self):
        cal = GWConformalCalibrator(_small_model())
        cal.calibrate(_make_fake_loader(), device="cpu")
        assert cal.is_calibrated

    def test_predict_output_shapes(self):
        cal = GWConformalCalibrator(_small_model())
        cal.calibrate(_make_fake_loader(), device="cpu")
        strain = torch.randn(4, 2, 256)
        point, lower, upper = cal.predict(strain)
        assert point.shape == (4, N_PARAMS)
        assert lower.shape == (4, N_PARAMS)
        assert upper.shape == (4, N_PARAMS)

    def test_intervals_are_symmetric(self):
        cal = GWConformalCalibrator(_small_model())
        cal.calibrate(_make_fake_loader(), device="cpu")
        strain = torch.randn(4, 2, 256)
        point, lower, upper = cal.predict(strain)
        # upper - point == point - lower for each sample/param
        assert torch.allclose(upper - point, point - lower, atol=1e-5)

    def test_lower_le_upper(self):
        cal = GWConformalCalibrator(_small_model())
        cal.calibrate(_make_fake_loader(), device="cpu")
        _, lower, upper = cal.predict(torch.randn(4, 2, 256))
        assert torch.all(lower <= upper)

    def test_save_load_roundtrip(self, tmp_path):
        cal = GWConformalCalibrator(_small_model())
        cal.calibrate(_make_fake_loader(), device="cpu", alpha=0.05)
        q_hat_before = cal.q_hat.clone()

        save_path = str(tmp_path / "q_hat.npz")
        cal.save(save_path)

        cal2 = GWConformalCalibrator(_small_model())
        cal2.load(save_path)
        assert torch.allclose(cal2.q_hat, q_hat_before)
        assert cal2._alpha == 0.05
        assert cal2.is_calibrated

    def test_coverage_report_keys(self):
        cal = GWConformalCalibrator(_small_model())
        cal.calibrate(_make_fake_loader(n=200), device="cpu", alpha=0.1)
        report = cal.coverage_report(_make_fake_loader(n=100), device="cpu")
        assert "coverage_per_param" in report
        assert "mean_width_per_param" in report
        assert "overall_coverage" in report
        assert "alpha" in report

    def test_coverage_report_values_in_range(self):
        cal = GWConformalCalibrator(_small_model())
        cal.calibrate(_make_fake_loader(n=200), device="cpu", alpha=0.1)
        report = cal.coverage_report(_make_fake_loader(n=100), device="cpu")
        for cov in report["coverage_per_param"].values():
            assert 0.0 <= cov <= 1.0
        assert 0.0 <= report["overall_coverage"] <= 1.0
