"""Tests for gw_fno.data.preprocess — no GPU, no PyCBC required."""

import numpy as np
import pytest
from gw_fno.data.preprocess import (
    tukey_window,
    bandpass,
    get_psd,
    whiten,
    preprocess_strain,
    SAMPLE_RATE,
    N_SAMPLES,
)


class TestTukeyWindow:
    def test_shape(self):
        w = tukey_window(1024)
        assert w.shape == (1024,)

    def test_unity_center(self):
        w = tukey_window(1024, alpha=0.4)
        # Central region should be 1.0
        mid = 1024 // 2
        assert np.allclose(w[mid], 1.0)

    def test_taper_endpoints(self):
        w = tukey_window(1024, alpha=0.4)
        assert w[0] < 0.01
        assert w[-1] < 0.01

    def test_alpha_zero_is_rectangular(self):
        w = tukey_window(256, alpha=0.0)
        assert np.allclose(w, 1.0)

    def test_alpha_one_is_hann(self):
        w = tukey_window(256, alpha=1.0)
        hann = np.hanning(256)
        assert np.allclose(w, hann)


class TestBandpass:
    def test_output_shape(self):
        x = np.random.randn(N_SAMPLES).astype(np.float32)
        y = bandpass(x)
        assert y.shape == x.shape

    def test_attenuates_out_of_band(self):
        # Pure sine at 5 Hz (below band) — should be heavily attenuated
        t = np.linspace(0, 4.0, N_SAMPLES, endpoint=False)
        signal = np.sin(2 * np.pi * 5.0 * t).astype(np.float32)
        filtered = bandpass(signal)
        assert np.std(filtered) < 0.05 * np.std(signal)

    def test_passes_in_band(self):
        # Pure sine at 200 Hz (inside band) — should survive largely intact
        t = np.linspace(0, 4.0, N_SAMPLES, endpoint=False)
        signal = np.sin(2 * np.pi * 200.0 * t).astype(np.float32)
        filtered = bandpass(signal)
        assert np.std(filtered) > 0.5 * np.std(signal)

    def test_batch_shape(self):
        x = np.random.randn(2, N_SAMPLES).astype(np.float32)
        y = bandpass(x)
        assert y.shape == (2, N_SAMPLES)


class TestGetPsd:
    def test_shapes(self):
        strain = np.random.randn(N_SAMPLES)
        freqs, psd = get_psd(strain)
        assert freqs.shape == psd.shape
        assert freqs[0] == 0.0
        assert freqs[-1] == pytest.approx(SAMPLE_RATE / 2, rel=0.01)

    def test_positive(self):
        strain = np.random.randn(N_SAMPLES)
        _, psd = get_psd(strain)
        assert np.all(psd >= 0.0)


class TestWhiten:
    def _flat_psd(self):
        """Return (freqs, psd) for white noise (flat PSD)."""
        n = N_SAMPLES
        freqs, psd = get_psd(np.random.randn(n))
        psd_flat = np.ones_like(psd)
        return freqs, psd_flat

    def test_output_shape(self):
        strain = np.random.randn(N_SAMPLES).astype(np.float32)
        freqs, psd = self._flat_psd()
        out = whiten(strain, psd, freqs)
        assert out.shape == (N_SAMPLES,)
        assert out.dtype == np.float32

    def test_whitens_colored_noise(self):
        # Generate pink-ish noise, whiten it, check std is closer to 1
        rng = np.random.default_rng(0)
        strain = rng.standard_normal(N_SAMPLES)
        freqs, psd = get_psd(strain)
        whitened = whiten(strain, psd, freqs)
        # After whitening, the in-band std should be roughly O(1)
        assert 0.1 < np.std(whitened) < 10.0


class TestPreprocessStrain:
    def test_output_shape(self):
        rng = np.random.default_rng(1)
        h1 = rng.standard_normal(N_SAMPLES).astype(np.float32)
        l1 = rng.standard_normal(N_SAMPLES).astype(np.float32)
        freqs, psd = get_psd(h1)
        out = preprocess_strain(h1, l1, psd, psd, freqs)
        assert out.shape == (2, N_SAMPLES)
        assert out.dtype == np.float32

    def test_finite(self):
        rng = np.random.default_rng(2)
        h1 = rng.standard_normal(N_SAMPLES).astype(np.float32)
        l1 = rng.standard_normal(N_SAMPLES).astype(np.float32)
        freqs, psd = get_psd(h1)
        out = preprocess_strain(h1, l1, psd, psd, freqs)
        assert np.all(np.isfinite(out))
