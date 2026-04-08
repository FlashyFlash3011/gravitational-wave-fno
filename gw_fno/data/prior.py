"""BBH prior: parameter bounds, sampling, and normalization transforms."""

from __future__ import annotations

import numpy as np

# Parameter names in the order used throughout the codebase
PARAM_NAMES = ["mc", "q", "chi_eff", "dl", "iota", "ra", "dec", "psi", "tc"]
N_PARAMS = len(PARAM_NAMES)

# (low, high) bounds in physical units
_BOUNDS_PHYSICAL: dict[str, tuple[float, float]] = {
    "mc":      (5.0,   100.0),    # chirp mass [M_sun]
    "q":       (0.05,  1.0),      # mass ratio m2/m1
    "chi_eff": (-1.0,  1.0),      # effective aligned spin
    "dl":      (100.0, 4000.0),   # luminosity distance [Mpc]
    "iota":    (0.0,   np.pi),    # inclination [rad]
    "ra":      (0.0,   2 * np.pi),# right ascension [rad]
    "dec":     (-np.pi / 2, np.pi / 2),  # declination [rad]
    "psi":     (0.0,   np.pi),    # polarization [rad]
    "tc":      (-0.1,  0.1),      # merger time offset [s]
}

# Parameters sampled in log-space before z-scoring
_LOG_PARAMS = {"mc", "dl"}


class BBHPrior:
    """Samples BBH parameters and provides normalization utilities.

    Parameters that span orders of magnitude (Mc, dL) are sampled in
    log-space so the network sees a more uniform distribution.

    Normalization stats (mean/std) are fit on a training draw and then
    reused for validation, calibration, and inference.
    """

    param_names: list[str] = PARAM_NAMES
    n_params: int = N_PARAMS

    def __init__(self) -> None:
        self._norm_mean: np.ndarray | None = None
        self._norm_std: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample(self, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Return (n, N_PARAMS) array of physical-unit BBH parameters.

        Mc and dL are sampled with log-uniform distributions; all others
        are sampled uniformly, with iota and dec using their natural
        geometric priors (sin and cos respectively).
        """
        rng = rng or np.random.default_rng()
        samples = np.empty((n, N_PARAMS), dtype=np.float64)

        for j, name in enumerate(PARAM_NAMES):
            lo, hi = _BOUNDS_PHYSICAL[name]
            if name in _LOG_PARAMS:
                samples[:, j] = np.exp(rng.uniform(np.log(lo), np.log(hi), size=n))
            elif name == "iota":
                # sin prior: p(iota) ∝ sin(iota), CDF inverse
                u = rng.uniform(0.0, 1.0, size=n)
                samples[:, j] = np.arccos(1.0 - 2.0 * u)
            elif name == "dec":
                # cos prior: p(dec) ∝ cos(dec), CDF inverse
                u = rng.uniform(0.0, 1.0, size=n)
                samples[:, j] = np.arcsin(2.0 * u - 1.0)
            else:
                samples[:, j] = rng.uniform(lo, hi, size=n)

        return samples

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def fit_normalizer(self, params: np.ndarray) -> None:
        """Fit mean/std from a (N, N_PARAMS) array of physical parameters."""
        transformed = self._to_transformed(params)
        self._norm_mean = transformed.mean(axis=0)
        self._norm_std = transformed.std(axis=0) + 1e-8

    def normalize(self, params: np.ndarray) -> np.ndarray:
        """(N, N_PARAMS) physical → normalized float32."""
        assert self._norm_mean is not None, "Call fit_normalizer() first."
        transformed = self._to_transformed(params)
        return ((transformed - self._norm_mean) / self._norm_std).astype(np.float32)

    def denormalize(self, params_norm: np.ndarray) -> np.ndarray:
        """Normalized → physical units float64."""
        assert self._norm_mean is not None, "Call fit_normalizer() first."
        transformed = params_norm * self._norm_std + self._norm_mean
        return self._from_transformed(transformed)

    def save_stats(self, path: str) -> None:
        """Save normalizer stats to an .npz file."""
        assert self._norm_mean is not None
        np.savez(
            path,
            norm_mean=self._norm_mean,
            norm_std=self._norm_std,
            param_names=np.array(PARAM_NAMES),
        )

    def load_stats(self, path: str) -> None:
        """Load normalizer stats from an .npz file."""
        data = np.load(path, allow_pickle=True)
        self._norm_mean = data["norm_mean"]
        self._norm_std = data["norm_std"]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _to_transformed(self, params: np.ndarray) -> np.ndarray:
        """Apply log transform to log-space parameters."""
        out = params.copy().astype(np.float64)
        for j, name in enumerate(PARAM_NAMES):
            if name in _LOG_PARAMS:
                out[:, j] = np.log(params[:, j])
        return out

    def _from_transformed(self, transformed: np.ndarray) -> np.ndarray:
        """Invert log transform."""
        out = transformed.copy()
        for j, name in enumerate(PARAM_NAMES):
            if name in _LOG_PARAMS:
                out[:, j] = np.exp(transformed[:, j])
        return out

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @staticmethod
    def param_index(name: str) -> int:
        return PARAM_NAMES.index(name)

    @staticmethod
    def bounds(name: str) -> tuple[float, float]:
        return _BOUNDS_PHYSICAL[name]
