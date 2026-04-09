"""Tests for StrainEncoder and MultiHeadAttentionPool."""

import torch
import pytest
from gw_fno.models.encoder import StrainEncoder, MultiHeadAttentionPool
from gw_fno.data.preprocess import N_SAMPLES


class TestMultiHeadAttentionPool:
    def test_output_shape(self):
        pool = MultiHeadAttentionPool(embed_dim=64, n_heads=4, latent_dim=128)
        x = torch.randn(3, 64, 256)
        out = pool(x)
        assert out.shape == (3, 128)

    def test_default_latent_dim_equals_embed(self):
        pool = MultiHeadAttentionPool(embed_dim=32, n_heads=4)
        x = torch.randn(2, 32, 100)
        out = pool(x)
        assert out.shape == (2, 32)

    def test_invalid_embed_dim_raises(self):
        with pytest.raises(AssertionError):
            MultiHeadAttentionPool(embed_dim=33, n_heads=4)

    def test_gradient_flows(self):
        pool = MultiHeadAttentionPool(embed_dim=16, n_heads=2, latent_dim=8)
        x = torch.randn(2, 16, 50, requires_grad=False)
        x.requires_grad_(True)
        out = pool(x)
        out.sum().backward()
        assert x.grad is not None


class TestStrainEncoder:
    @pytest.fixture
    def small_encoder(self):
        """Tiny encoder config for fast CPU tests."""
        return StrainEncoder(
            in_channels=2,
            fno_hidden=16,
            fno_layers=2,
            fno_modes=8,
            n_heads=4,
            latent_dim=32,
        )

    def test_output_shape(self, small_encoder):
        strain = torch.randn(2, 2, 256)
        z = small_encoder(strain)
        assert z.shape == (2, 32)

    def test_batch_independence(self, small_encoder):
        """Different batch elements should produce different outputs."""
        small_encoder.eval()
        strain = torch.randn(4, 2, 256)
        z = small_encoder(strain)
        # No two rows should be identical
        for i in range(4):
            for j in range(i + 1, 4):
                assert not torch.allclose(z[i], z[j])

    def test_gradient_flows(self, small_encoder):
        strain = torch.randn(2, 2, 256)
        z = small_encoder(strain)
        z.sum().backward()
        # Check at least one parameter has a gradient
        grads = [p.grad for p in small_encoder.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_full_length_cpu(self, small_encoder):
        """Smoke-test with the actual input length (no GPU needed here)."""
        strain = torch.randn(1, 2, N_SAMPLES)
        z = small_encoder(strain)
        assert z.shape == (1, 32)
        assert torch.all(torch.isfinite(z))
