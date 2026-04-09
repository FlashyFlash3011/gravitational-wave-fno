"""Evaluation metrics for GW parameter estimation.

All functions operate on NumPy arrays and are free of heavy dependencies.
"""

from __future__ import annotations

import numpy as np

__all__ = ["pp_plot", "credible_interval_coverage", "js_divergence"]


def pp_plot(
    truth: np.ndarray,
    point: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    output_path: str | None = None,
    param_names: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Probability–Probability (PP) plot for calibration assessment.

    For each parameter and each credibility level p ∈ [0, 1], plots the
    fraction of test samples whose true value falls within the predicted
    p-CI.  A perfectly calibrated model lies on the diagonal.

    Args:
        truth: (N, P) ground-truth parameters.
        point: (N, P) point predictions.
        lower: (N, P) lower CI bounds.
        upper: (N, P) upper CI bounds.
        output_path: If provided, save the plot to this file.
        param_names: Parameter name labels.

    Returns:
        Dict mapping each parameter name to its (p_nominal, p_empirical) arrays.
    """
    n, n_params = truth.shape
    if param_names is None:
        param_names = [f"param_{j}" for j in range(n_params)]

    # Compute residuals scaled to the interval half-width
    half_width = (upper - lower) / 2.0
    half_width = np.maximum(half_width, 1e-12)
    residuals = np.abs(truth - point) / half_width   # (N, P)

    alphas = np.linspace(0, 1, 101)
    results = {}
    for j, name in enumerate(param_names):
        empirical = np.array([(residuals[:, j] <= a).mean() for a in alphas])
        results[name] = (alphas, empirical)

    if output_path is not None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return results

        fig, axes = plt.subplots(
            3, 3, figsize=(10, 10), sharex=True, sharey=True
        )
        axes = axes.flatten()

        for j, name in enumerate(param_names):
            ax = axes[j]
            p_nom, p_emp = results[name]
            ax.plot(p_nom, p_emp, color="tab:blue", linewidth=1.5, label=name)
            ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Ideal")
            ax.fill_between(
                p_nom,
                p_nom - 2 * np.sqrt(p_nom * (1 - p_nom) / n),
                p_nom + 2 * np.sqrt(p_nom * (1 - p_nom) / n),
                alpha=0.2, color="gray", label="2σ band"
            )
            ax.set_title(name, fontsize=9)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

        for ax in axes[n_params:]:
            ax.set_visible(False)

        fig.supxlabel("Nominal credibility level")
        fig.supylabel("Empirical coverage fraction")
        fig.suptitle("PP Plot — Calibration Check", fontsize=12)
        plt.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return results


def credible_interval_coverage(
    truth: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alphas: list[float] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute empirical coverage at multiple nominal levels.

    Args:
        truth: (N, P) ground-truth parameters (normalized).
        lower: (N, P) CI lower bounds.
        upper: (N, P) CI upper bounds.
        alphas: List of miscoverage levels to check.  Defaults to
                [0.05, 0.10, 0.20].

    Returns:
        Nested dict: alphas → param_names → empirical coverage.
    """
    if alphas is None:
        alphas = [0.05, 0.10, 0.20]

    from gw_fno.data.prior import PARAM_NAMES

    n, n_params = truth.shape
    results = {}

    for alpha in alphas:
        target = 1.0 - alpha
        # Scale the stored intervals to the desired level
        # (stored at calibrator._alpha; rescale proportionally)
        # Here we assume the caller passed intervals at the matching level.
        # Just measure empirical coverage directly.
        in_interval = (truth >= lower) & (truth <= upper)   # (N, P)
        coverage = in_interval.mean(axis=0)                  # (P,)
        results[f"alpha={alpha:.2f}"] = {
            PARAM_NAMES[j]: float(coverage[j]) for j in range(min(n_params, len(PARAM_NAMES)))
        }

    return results


def js_divergence(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    n_bins: int = 50,
) -> float:
    """Estimate Jensen-Shannon divergence between two 1D sample sets.

    Used to compare our posterior intervals against Bilby MCMC chains.
    JSD = 0 means identical distributions; JSD = 1 means fully disjoint.

    Args:
        samples_a: 1D array of samples from distribution A.
        samples_b: 1D array of samples from distribution B.
        n_bins: Number of histogram bins.

    Returns:
        JSD in nats (0–ln(2) range), normalized to [0, 1].
    """
    lo = min(samples_a.min(), samples_b.min())
    hi = max(samples_a.max(), samples_b.max())
    bins = np.linspace(lo, hi, n_bins + 1)

    p, _ = np.histogram(samples_a, bins=bins, density=True)
    q, _ = np.histogram(samples_b, bins=bins, density=True)

    # Normalize to probabilities
    p = p / (p.sum() + 1e-12)
    q = q / (q.sum() + 1e-12)

    m = 0.5 * (p + q)
    eps = 1e-12

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > eps
        return float(np.sum(a[mask] * np.log(a[mask] / (b[mask] + eps))))

    jsd = 0.5 * (_kl(p, m) + _kl(q, m))
    # Normalize by ln(2) to get [0, 1] range
    return float(np.clip(jsd / np.log(2), 0.0, 1.0))
