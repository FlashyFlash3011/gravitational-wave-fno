"""User-facing inference API.

Typical usage::

    from gw_fno import GWInference

    model = GWInference.from_pretrained("FlashyFlash3011/gw-fno-bbh-o3")
    result = model.infer(h1_strain, l1_strain, gps_time=1126259462.4)

    print(result.chirp_mass)
    # GWPosteriorParam(median=28.3, ci_lower=24.1, ci_upper=33.7, coverage=0.9)

    result.summary()
    result.corner_plot("gw150914_corner.png")
    result.sky_map("gw150914_sky.png")
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SOLARIS_ROOT = _REPO_ROOT.parent / "Solaris"
if str(_SOLARIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOLARIS_ROOT))

from solaris.utils import load_checkpoint

from gw_fno.data.prior import BBHPrior, PARAM_NAMES
from gw_fno.data.preprocess import preprocess_strain, get_psd, SAMPLE_RATE, N_SAMPLES
from gw_fno.models.gw_net import GWNet
from gw_fno.models.calibration import GWConformalCalibrator

__all__ = ["GWInference", "GWPosterior", "GWPosteriorParam"]

# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class GWPosteriorParam:
    """Calibrated estimate for a single BBH parameter.

    Attributes:
        median: Point estimate (physical units).
        ci_lower: Lower bound of the calibrated interval (physical units).
        ci_upper: Upper bound of the calibrated interval (physical units).
        coverage: Target coverage level (e.g. 0.9 means the interval
            contains the true value ≥90% of the time, by construction).
        name: Parameter name (e.g. "mc", "dl").
        unit: Physical unit string (e.g. "M_sun", "Mpc").
    """

    median: float
    ci_lower: float
    ci_upper: float
    coverage: float
    name: str = ""
    unit: str = ""

    def __repr__(self) -> str:
        return (
            f"GWPosteriorParam({self.name}={self.median:.3g} "
            f"[{self.ci_lower:.3g}, {self.ci_upper:.3g}] "
            f"{self.unit}, {int(self.coverage*100)}% CI)"
        )


_PARAM_UNITS = {
    "mc":      "M_sun",
    "q":       "",
    "chi_eff": "",
    "dl":      "Mpc",
    "iota":    "rad",
    "ra":      "rad",
    "dec":     "rad",
    "psi":     "rad",
    "tc":      "s",
}

_PARAM_LABELS = {
    "mc":      "Chirp mass",
    "q":       "Mass ratio",
    "chi_eff": "Eff. spin",
    "dl":      "Distance",
    "iota":    "Inclination",
    "ra":      "R.A.",
    "dec":     "Dec.",
    "psi":     "Polarization",
    "tc":      "Merger time offset",
}


@dataclass
class GWPosterior:
    """Full parameter estimation result for a gravitational-wave event.

    All parameters are in physical units.  Each attribute is a
    :class:`GWPosteriorParam` with a point estimate and calibrated CI.
    """

    chirp_mass:      GWPosteriorParam
    mass_ratio:      GWPosteriorParam
    effective_spin:  GWPosteriorParam
    distance_mpc:    GWPosteriorParam
    inclination:     GWPosteriorParam
    ra:              GWPosteriorParam
    dec:             GWPosteriorParam
    polarization:    GWPosteriorParam
    merger_time_offset: GWPosteriorParam

    inference_time_ms: float = 0.0
    event_gps_time: Optional[float] = None

    # Map attribute names → PARAM_NAMES order
    _ATTR_ORDER = [
        "chirp_mass", "mass_ratio", "effective_spin", "distance_mpc",
        "inclination", "ra", "dec", "polarization", "merger_time_offset",
    ]

    def summary(self) -> str:
        """Return a formatted summary table."""
        lines = []
        lines.append(
            f"{'Parameter':<22} {'Median':>10} {'CI lower':>10} {'CI upper':>10}  Unit"
        )
        lines.append("-" * 64)
        for attr, name in zip(self._ATTR_ORDER, PARAM_NAMES):
            p: GWPosteriorParam = getattr(self, attr)
            lines.append(
                f"{_PARAM_LABELS[name]:<22} {p.median:>10.4g} "
                f"{p.ci_lower:>10.4g} {p.ci_upper:>10.4g}  {p.unit}"
            )
        lines.append(f"\nInference time: {self.inference_time_ms:.1f} ms")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def corner_plot(self, output_path: str | Path) -> None:
        """Save a corner plot of the estimated parameters.

        Uses the calibrated intervals to draw ±1σ-equivalent bands on each
        marginal.  Requires `corner>=2.2`.
        """
        try:
            import corner
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "corner and matplotlib are required for corner plots. "
                "Install with: pip install 'gw-fno[gw]'"
            )

        medians = np.array([getattr(self, a).median for a in self._ATTR_ORDER])
        lowers  = np.array([getattr(self, a).ci_lower for a in self._ATTR_ORDER])
        uppers  = np.array([getattr(self, a).ci_upper for a in self._ATTR_ORDER])

        # Build a fake posterior from uniform samples within the CI
        rng = np.random.default_rng(0)
        n_fake = 2000
        fake_samples = rng.uniform(lowers, uppers, size=(n_fake, len(PARAM_NAMES)))

        labels = [_PARAM_LABELS[n] for n in PARAM_NAMES]
        fig = corner.corner(
            fake_samples,
            labels=labels,
            truths=medians,
            truth_color="tab:orange",
            quantiles=[0.05, 0.5, 0.95],
            show_titles=True,
            title_kwargs={"fontsize": 10},
        )
        fig.suptitle("GW parameter estimates (conformal CIs)", y=1.01)
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        plt.close(fig)

    def sky_map(self, output_path: str | Path) -> None:
        """Save a HEALPix sky map showing the estimated sky position.

        Requires `ligo.skymap>=2.0`.
        """
        try:
            import ligo.skymap.plot  # noqa: F401
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from astropy.coordinates import SkyCoord
            import astropy.units as u
        except ImportError:
            raise ImportError(
                "ligo.skymap and astropy are required for sky maps. "
                "Install with: pip install 'gw-fno[gw]'"
            )

        ra_med  = self.ra.median
        dec_med = self.dec.median
        ra_err  = (self.ra.ci_upper - self.ra.ci_lower) / 2
        dec_err = (self.dec.ci_upper - self.dec.ci_lower) / 2

        fig = plt.figure(figsize=(8, 5))
        ax = plt.axes(projection="astro hours mollweide")
        ax.grid()
        ax.scatter(
            ra_med, dec_med,
            transform=ax.get_transform("world"),
            s=100, color="tab:orange", zorder=5, label="Median",
        )
        # Draw an ellipse approximating the CI
        from matplotlib.patches import Ellipse
        ellipse = Ellipse(
            xy=(ra_med, dec_med),
            width=2 * np.degrees(ra_err),
            height=2 * np.degrees(dec_err),
            angle=0,
            transform=ax.get_transform("world"),
            fill=False, edgecolor="tab:orange", linewidth=1.5,
            label=f"{int(self.ra.coverage*100)}% CI",
        )
        ax.add_patch(ellipse)
        ax.legend(loc="lower right")
        ax.set_title("Sky localization")
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# GWInference
# ---------------------------------------------------------------------------

class GWInference:
    """Load a trained GWNet + calibration state and run inference on events.

    Args:
        model: Trained GWNet.
        calibrator: Fitted GWConformalCalibrator.
        prior: BBHPrior with normalizer stats loaded.
        psd_h1: H1 PSD for whitening (shape (M,)).
        psd_l1: L1 PSD for whitening (shape (M,)).
        psd_freqs: Frequency bins for the PSDs (shape (M,)).
        device: Inference device.
    """

    def __init__(
        self,
        model: GWNet,
        calibrator: GWConformalCalibrator,
        prior: BBHPrior,
        psd_h1: np.ndarray,
        psd_l1: np.ndarray,
        psd_freqs: np.ndarray,
        device: torch.device,
    ) -> None:
        self.model = model
        self.calibrator = calibrator
        self.prior = prior
        self.psd_h1 = psd_h1
        self.psd_l1 = psd_l1
        self.psd_freqs = psd_freqs
        self.device = device

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "FlashyFlash3011/gw-fno-bbh-o3",
        device: str | torch.device | None = None,
        cache_dir: str | None = None,
    ) -> "GWInference":
        """Download model + calibration + PSDs from Hugging Face Hub.

        Args:
            repo_id: Hugging Face Hub repository ID.
            device: Inference device.  Auto-selects CUDA/CPU if None.
            cache_dir: Local directory to cache downloaded files.

        Returns:
            Ready-to-use GWInference instance.
        """
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            raise ImportError(
                "huggingface-hub is required for from_pretrained(). "
                "Install with: pip install 'gw-fno[gw]'"
            )

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device)

        def _download(filename: str) -> str:
            return hf_hub_download(
                repo_id=repo_id, filename=filename, cache_dir=cache_dir
            )

        model_path    = _download("model.pt")
        conformal_path = _download("conformal.npz")
        norm_stats_path = _download("norm_stats.npz")
        psds_path     = _download("psds.npz")

        return cls.from_local(
            model_path=model_path,
            conformal_path=conformal_path,
            norm_stats_path=norm_stats_path,
            psds_path=psds_path,
            device=device,
        )

    @classmethod
    def from_local(
        cls,
        model_path: str | Path,
        conformal_path: str | Path,
        norm_stats_path: str | Path,
        psds_path: str | Path,
        device: str | torch.device | None = None,
    ) -> "GWInference":
        """Load a locally saved model + calibration state.

        Args:
            model_path: Path to model checkpoint (best.pt from train.py).
            conformal_path: Path to conformal calibration (conformal.npz).
            norm_stats_path: Path to normalizer stats (norm_stats.npz).
            psds_path: Path to PSD file (psds.npz from fetch_psds.py).
            device: Inference device.

        Returns:
            Ready-to-use GWInference instance.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device)

        # Model
        ckpt = load_checkpoint(str(model_path), map_location=device)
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

        # Calibration
        calibrator = GWConformalCalibrator(model)
        calibrator.load(str(conformal_path))

        # Normalizer
        prior = BBHPrior()
        prior.load_stats(str(norm_stats_path))

        # PSDs
        psds = np.load(psds_path)

        return cls(
            model=model,
            calibrator=calibrator,
            prior=prior,
            psd_h1=psds["psd_h1"],
            psd_l1=psds["psd_l1"],
            psd_freqs=psds["freqs"],
            device=device,
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def infer(
        self,
        h1_strain: np.ndarray,
        l1_strain: np.ndarray,
        gps_time: float | None = None,
        psd_h1: np.ndarray | None = None,
        psd_l1: np.ndarray | None = None,
    ) -> GWPosterior:
        """Estimate BBH parameters from a pair of detector strain arrays.

        Args:
            h1_strain: (N,) raw H1 strain (not whitened).  N ≥ 16384.
                Pass 4 seconds centred on the merger at 4096 Hz.
            l1_strain: (N,) raw L1 strain (not whitened).
            gps_time: GPS time of the event (used for metadata only).
            psd_h1: Optional per-event H1 PSD.  If None, uses the stored
                template PSD from ``from_pretrained()`` / ``from_local()``.
            psd_l1: Optional per-event L1 PSD.

        Returns:
            :class:`GWPosterior` with calibrated parameter estimates.
        """
        import time

        psd_h1 = psd_h1 if psd_h1 is not None else self.psd_h1
        psd_l1 = psd_l1 if psd_l1 is not None else self.psd_l1

        # Preprocess: whiten + bandpass + Tukey window → (2, 16384)
        strain_np = preprocess_strain(
            h1_strain[-N_SAMPLES:] if len(h1_strain) > N_SAMPLES else h1_strain,
            l1_strain[-N_SAMPLES:] if len(l1_strain) > N_SAMPLES else l1_strain,
            psd_h1, psd_l1, self.psd_freqs,
        )

        strain_t = torch.from_numpy(strain_np).unsqueeze(0).to(self.device)  # (1, 2, L)

        t0 = time.perf_counter()
        point, lower, upper = self.calibrator.predict(strain_t)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        # Denormalize from normalized → physical units
        point_phys = self.prior.denormalize(point.cpu().numpy())  # (1, 9)
        lower_phys = self.prior.denormalize(lower.cpu().numpy())
        upper_phys = self.prior.denormalize(upper.cpu().numpy())

        alpha = self.calibrator._alpha
        coverage = 1.0 - alpha

        def _param(j: int, attr_name: str) -> GWPosteriorParam:
            name = PARAM_NAMES[j]
            return GWPosteriorParam(
                median=float(point_phys[0, j]),
                ci_lower=float(lower_phys[0, j]),
                ci_upper=float(upper_phys[0, j]),
                coverage=coverage,
                name=name,
                unit=_PARAM_UNITS[name],
            )

        return GWPosterior(
            chirp_mass       = _param(0, "chirp_mass"),
            mass_ratio       = _param(1, "mass_ratio"),
            effective_spin   = _param(2, "effective_spin"),
            distance_mpc     = _param(3, "distance_mpc"),
            inclination      = _param(4, "inclination"),
            ra               = _param(5, "ra"),
            dec              = _param(6, "dec"),
            polarization     = _param(7, "polarization"),
            merger_time_offset = _param(8, "merger_time_offset"),
            inference_time_ms = elapsed_ms,
            event_gps_time   = gps_time,
        )
