"""Tests for BBHPrior and GWDataset (no GPU, no PyCBC, no real HDF5 required)."""

import os
import tempfile

import h5py
import numpy as np
import pytest
import torch

from gw_fno.data.prior import BBHPrior, PARAM_NAMES, N_PARAMS
from gw_fno.data.dataset import GWDataset, build_gw_dataloader, SPLIT_TRAIN, SPLIT_VAL, SPLIT_CAL
from gw_fno.data.preprocess import N_SAMPLES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_dummy_hdf5(path: str, n: int = 100) -> None:
    """Write a minimal valid HDF5 dataset for testing."""
    rng = np.random.default_rng(0)
    strain = rng.standard_normal((n, 2, N_SAMPLES)).astype(np.float32)
    params = rng.uniform(0, 1, (n, N_PARAMS)).astype(np.float64)
    splits = np.zeros(n, dtype=np.int8)
    splits[80:90] = SPLIT_VAL
    splits[90:] = SPLIT_CAL

    with h5py.File(path, "w") as f:
        f.create_dataset("strain", data=strain)
        f.create_dataset("params", data=params)
        f.create_dataset("splits", data=splits)
        f.attrs["param_names"] = PARAM_NAMES
        f.attrs["sample_rate"] = 4096
        f.attrs["n_samples"] = N_SAMPLES


# ---------------------------------------------------------------------------
# BBHPrior tests
# ---------------------------------------------------------------------------

class TestBBHPrior:
    def test_sample_shape(self):
        prior = BBHPrior()
        samples = prior.sample(200)
        assert samples.shape == (200, N_PARAMS)

    def test_sample_within_bounds(self):
        prior = BBHPrior()
        samples = prior.sample(1000, rng=np.random.default_rng(42))
        for j, name in enumerate(PARAM_NAMES):
            lo, hi = prior.bounds(name)
            assert np.all(samples[:, j] >= lo), f"{name} below lower bound"
            assert np.all(samples[:, j] <= hi), f"{name} above upper bound"

    def test_normalize_denormalize_roundtrip(self):
        prior = BBHPrior()
        samples = prior.sample(500, rng=np.random.default_rng(1))
        prior.fit_normalizer(samples)

        normed = prior.normalize(samples)
        recovered = prior.denormalize(normed)
        assert np.allclose(recovered, samples, rtol=1e-5, atol=1e-6)

    def test_normalized_stats(self):
        prior = BBHPrior()
        samples = prior.sample(2000, rng=np.random.default_rng(2))
        prior.fit_normalizer(samples)
        normed = prior.normalize(samples)
        # Mean should be ~0 and std ~1 for each parameter
        assert np.allclose(normed.mean(axis=0), 0.0, atol=0.05)
        assert np.allclose(normed.std(axis=0), 1.0, atol=0.1)

    def test_save_load_stats(self, tmp_path):
        prior = BBHPrior()
        samples = prior.sample(200)
        prior.fit_normalizer(samples)

        stats_file = str(tmp_path / "norm_stats.npz")
        prior.save_stats(stats_file)

        prior2 = BBHPrior()
        prior2.load_stats(stats_file)

        normed1 = prior.normalize(samples)
        normed2 = prior2.normalize(samples)
        assert np.allclose(normed1, normed2)

    def test_param_index(self):
        assert BBHPrior.param_index("mc") == 0
        assert BBHPrior.param_index("tc") == N_PARAMS - 1

    def test_mc_q_positive(self):
        prior = BBHPrior()
        samples = prior.sample(100)
        assert np.all(samples[:, 0] > 0)   # mc
        assert np.all(samples[:, 1] > 0)   # q


# ---------------------------------------------------------------------------
# GWDataset tests
# ---------------------------------------------------------------------------

class TestGWDataset:
    @pytest.fixture
    def hdf5_path(self, tmp_path):
        path = str(tmp_path / "test_dataset.h5")
        _make_dummy_hdf5(path, n=100)
        return path

    @pytest.fixture
    def prior_with_stats(self):
        prior = BBHPrior()
        samples = prior.sample(500)
        prior.fit_normalizer(samples)
        return prior

    def test_len_train(self, hdf5_path):
        ds = GWDataset(hdf5_path, split="train")
        assert len(ds) == 80

    def test_len_val(self, hdf5_path):
        ds = GWDataset(hdf5_path, split="val")
        assert len(ds) == 10

    def test_len_cal(self, hdf5_path):
        ds = GWDataset(hdf5_path, split="cal")
        assert len(ds) == 10

    def test_item_shapes(self, hdf5_path, prior_with_stats):
        ds = GWDataset(hdf5_path, split="train", prior=prior_with_stats)
        item = ds[0]
        assert item["strain"].shape == (2, N_SAMPLES)
        assert item["params"].shape == (N_PARAMS,)

    def test_item_dtype(self, hdf5_path, prior_with_stats):
        ds = GWDataset(hdf5_path, split="train", prior=prior_with_stats)
        item = ds[0]
        assert item["strain"].dtype == torch.float32
        assert item["params"].dtype == torch.float32

    def test_no_prior_returns_physical(self, hdf5_path):
        ds = GWDataset(hdf5_path, split="train", prior=None)
        item = ds[0]
        assert item["params"].shape == (N_PARAMS,)

    def test_invalid_split_raises(self, hdf5_path):
        with pytest.raises(ValueError, match="split must be"):
            GWDataset(hdf5_path, split="test")

    def test_dataloader_batch(self, hdf5_path, prior_with_stats):
        loader = build_gw_dataloader(hdf5_path, "train", prior_with_stats, batch_size=16)
        batch = next(iter(loader))
        assert batch["strain"].shape == (16, 2, N_SAMPLES)
        assert batch["params"].shape == (16, N_PARAMS)
