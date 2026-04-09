"""Tests for GWNet end-to-end forward pass."""

import torch
import pytest
from gw_fno.models.gw_net import GWNet, RegressionHead
from gw_fno.data.prior import N_PARAMS


class TestRegressionHead:
    def test_output_shape(self):
        head = RegressionHead(latent_dim=64, n_params=N_PARAMS)
        z = torch.randn(4, 64)
        out = head(z)
        assert out.shape == (4, N_PARAMS)

    def test_no_activation_on_output(self):
        """Output should not be clamped — can be any real value."""
        head = RegressionHead(latent_dim=32, n_params=3)
        z = torch.randn(100, 32) * 10
        out = head(z)
        assert out.min() < -1.0 or out.max() > 1.0


class TestGWNet:
    @pytest.fixture
    def small_model(self):
        return GWNet(
            in_channels=2,
            fno_hidden=16,
            fno_layers=2,
            fno_modes=8,
            n_heads=4,
            latent_dim=32,
            n_params=N_PARAMS,
        )

    def test_output_shape(self, small_model):
        strain = torch.randn(3, 2, 256)
        out = small_model(strain)
        assert out.shape == (3, N_PARAMS)

    def test_output_dtype(self, small_model):
        strain = torch.randn(2, 2, 256)
        out = small_model(strain)
        assert out.dtype == torch.float32

    def test_finite_output(self, small_model):
        strain = torch.randn(2, 2, 256)
        out = small_model(strain)
        assert torch.all(torch.isfinite(out))

    def test_gradient_flows_to_input(self, small_model):
        strain = torch.randn(2, 2, 256, requires_grad=True)
        out = small_model(strain)
        out.sum().backward()
        assert strain.grad is not None

    def test_num_parameters(self, small_model):
        n = small_model.num_parameters()
        assert n > 0

    def test_config_stored(self, small_model):
        assert "fno_hidden" in small_model.config
        assert small_model.config["fno_hidden"] == 16

    def test_train_eval_modes(self, small_model):
        small_model.train()
        assert small_model.training
        small_model.eval()
        assert not small_model.training
