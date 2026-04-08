"""Generate the synthetic BBH injection dataset and write it to HDF5.

Pipeline per sample:
  1. Sample BBH parameters from BBHPrior
  2. Generate IMRPhenomD waveform (PyCBC)
  3. Project onto H1 + L1 via antenna patterns + time delay
  4. Inject into colored Gaussian noise (PSD from fetch_psds.py)
  5. Whiten + bandpass + Tukey window → store (2, 16384) float32 strain

Split assignment: 80% train / 10% val / 10% cal (deterministic from index).

Requires: pycbc>=2.4, gwpy>=3.0  (install with `pip install 'gw-fno[gw]'`)

Usage:
    python scripts/generate_dataset.py \\
        --n-samples 50000 \\
        --output data/bbh_dataset.h5 \\
        --psd-path checkpoints/psds.npz \\
        --seed 42
"""

from __future__ import annotations

import sys
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import h5py
from tqdm import tqdm

from gw_fno.data.prior import BBHPrior, N_PARAMS, PARAM_NAMES
from gw_fno.data.preprocess import (
    preprocess_strain,
    SAMPLE_RATE,
    N_SAMPLES,
)
from gw_fno.physics.waveforms import generate_waveform, project_onto_detectors

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# GPS reference time used for antenna pattern calculations
_GPS_REF = 1187008882.4   # GW170817 merger


def _make_colored_noise(
    psd: np.ndarray,
    freqs: np.ndarray,
    n: int,
    sample_rate: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate one realization of Gaussian noise with the given PSD.

    Uses the standard Fourier-domain method: draw random complex Gaussian
    coefficients, weight by sqrt(PSD), IFFT → real time series.
    """
    from scipy.fft import rfftfreq, irfft

    f_bins = rfftfreq(n, d=1.0 / sample_rate)
    psd_interp = np.interp(f_bins, freqs, psd)
    psd_interp[0] = 0.0  # zero DC

    # One-sided → two-sided amplitude spectral density scaling
    sigma = np.sqrt(0.5 * psd_interp * sample_rate)

    noise_fft = sigma * (rng.standard_normal(len(f_bins)) + 1j * rng.standard_normal(len(f_bins)))
    noise = irfft(noise_fft, n=n)
    return noise.astype(np.float32)


def _extract_window(signal: np.ndarray, n: int) -> np.ndarray:
    """Return the last *n* samples (merger is always near the end of the waveform)."""
    if len(signal) >= n:
        return signal[-n:].copy()
    # Pad with zeros at the start if waveform is too short
    out = np.zeros(n, dtype=np.float32)
    out[n - len(signal):] = signal
    return out


def generate(
    n_samples: int,
    output: str,
    psd_path: str,
    seed: int = 42,
) -> None:
    psd_data = np.load(psd_path)
    freqs = psd_data["freqs"]
    psd_h1 = psd_data["psd_h1"]
    psd_l1 = psd_data["psd_l1"]

    rng = np.random.default_rng(seed)
    prior = BBHPrior()

    log.info(f"Sampling {n_samples} BBH parameters...")
    all_params = prior.sample(n_samples, rng=rng)   # (N, 9)

    # Fit normalizer on the training split (first 80%)
    n_train = int(0.8 * n_samples)
    prior.fit_normalizer(all_params[:n_train])

    # Split codes: 0=train, 1=val, 2=cal
    splits = np.zeros(n_samples, dtype=np.int8)
    n_val = int(0.1 * n_samples)
    splits[n_train: n_train + n_val] = 1
    splits[n_train + n_val:] = 2

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, "w") as f:
        ds_strain = f.create_dataset(
            "strain", shape=(n_samples, 2, N_SAMPLES), dtype=np.float32,
            compression="gzip", compression_opts=4, chunks=(64, 2, N_SAMPLES),
        )
        ds_params = f.create_dataset(
            "params", shape=(n_samples, N_PARAMS), dtype=np.float64,
        )
        ds_splits = f.create_dataset("splits", data=splits)
        f.attrs["param_names"] = PARAM_NAMES
        f.attrs["sample_rate"] = SAMPLE_RATE
        f.attrs["n_samples"] = N_SAMPLES
        f.attrs["seed"] = seed

        n_failed = 0
        for i in tqdm(range(n_samples), desc="Generating injections"):
            p = all_params[i]
            mc, q, chi_eff, dl, iota, ra, dec, psi, tc = p

            try:
                hp, hc = generate_waveform(mc, q, chi_eff, dl, iota, sample_rate=SAMPLE_RATE)
                h1_sig, l1_sig = project_onto_detectors(
                    hp, hc, ra, dec, psi, tc, gps_ref=_GPS_REF, sample_rate=SAMPLE_RATE,
                )
            except Exception as exc:
                log.warning(f"Sample {i} waveform failed ({exc}), using zeros.")
                n_failed += 1
                ds_strain[i] = np.zeros((2, N_SAMPLES), dtype=np.float32)
                ds_params[i] = p
                continue

            # Extract fixed-length window around merger
            h1_win = _extract_window(h1_sig, N_SAMPLES)
            l1_win = _extract_window(l1_sig, N_SAMPLES)

            # Add colored noise
            noise_h1 = _make_colored_noise(psd_h1, freqs, N_SAMPLES, SAMPLE_RATE, rng)
            noise_l1 = _make_colored_noise(psd_l1, freqs, N_SAMPLES, SAMPLE_RATE, rng)
            h1_noisy = h1_win + noise_h1
            l1_noisy = l1_win + noise_l1

            # Whiten + bandpass
            strain = preprocess_strain(
                h1_noisy, l1_noisy, psd_h1, psd_l1, freqs, sample_rate=SAMPLE_RATE,
            )   # (2, N_SAMPLES) float32

            ds_strain[i] = strain
            ds_params[i] = p

    log.info(f"Done. Wrote {n_samples} samples to {output_path} ({n_failed} failed).")

    # Save normalizer stats alongside the dataset
    stats_path = output_path.parent / "norm_stats.npz"
    prior.save_stats(str(stats_path))
    log.info(f"Normalizer stats saved to {stats_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BBH injection dataset")
    parser.add_argument("--n-samples", type=int, default=50_000)
    parser.add_argument("--output", default="data/bbh_dataset.h5")
    parser.add_argument("--psd-path", default="checkpoints/psds.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate(
        n_samples=args.n_samples,
        output=args.output,
        psd_path=args.psd_path,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
