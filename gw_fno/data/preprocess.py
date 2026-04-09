"""Strain preprocessing: whitening, bandpass, and windowing.

All functions operate on NumPy arrays and are free of heavy GW-library
dependencies so they can be used (and tested) without PyCBC/gwpy installed.
The only hard dependency is NumPy + SciPy.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt
from scipy.fft import rfft, irfft, rfftfreq

__all__ = [
    "tukey_window",
    "bandpass",
    "get_psd",
    "whiten",
    "preprocess_strain",
]

# Default detector sample rate and segment length used throughout the project
SAMPLE_RATE: int = 4096     # Hz
SEGMENT_DURATION: float = 4.0   # seconds
N_SAMPLES: int = int(SAMPLE_RATE * SEGMENT_DURATION)  # 16384


def tukey_window(n: int, alpha: float = 0.4) -> np.ndarray:
    """Return a Tukey (tapered cosine) window of length *n*.

    *alpha* controls the fraction of the window inside the taper:
    alpha=0 → rectangular, alpha=1 → Hann.
    """
    if alpha <= 0:
        return np.ones(n)
    if alpha >= 1:
        return np.hanning(n)

    width = int(alpha * n / 2)
    window = np.ones(n)
    t = np.linspace(0, np.pi, width)
    window[:width] = 0.5 * (1 - np.cos(t))
    window[n - width:] = 0.5 * (1 - np.cos(t[::-1]))
    return window


def bandpass(
    strain: np.ndarray,
    low_hz: float = 20.0,
    high_hz: float = 2048.0,
    sample_rate: int = SAMPLE_RATE,
    order: int = 8,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter.

    Args:
        strain: (..., N) float array.
        low_hz: High-pass cutoff in Hz.
        high_hz: Low-pass cutoff in Hz.
        sample_rate: Samples per second.
        order: Filter order (applied twice for zero-phase → effective 2×order).

    Returns:
        Filtered array with the same shape as *strain*.
    """
    nyq = sample_rate / 2.0
    # Clamp to avoid Wn=1.0 (Nyquist), which scipy rejects
    wn_low = max(low_hz / nyq, 1e-6)
    wn_high = min(high_hz / nyq, 1.0 - 1e-6)
    sos = butter(order, [wn_low, wn_high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, strain, axis=-1).astype(strain.dtype)


def get_psd(
    strain: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    fft_length: int = 4,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the one-sided PSD via Welch's method.

    Args:
        strain: (N,) time-domain strain.
        sample_rate: Samples per second.
        fft_length: FFT segment length in seconds.
        overlap: Fractional overlap between segments [0, 1).

    Returns:
        (freqs, psd): frequency array [Hz] and one-sided PSD [1/Hz].
    """
    from scipy.signal import welch  # local import — scipy always available

    nperseg = int(fft_length * sample_rate)
    noverlap = int(overlap * nperseg)
    freqs, psd = welch(
        strain,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        window="hann",
        scaling="density",
    )
    return freqs.astype(np.float64), psd.astype(np.float64)


def whiten(
    strain: np.ndarray,
    psd: np.ndarray,
    freqs: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    low_hz: float = 20.0,
    high_hz: float = 2048.0,
) -> np.ndarray:
    """Whiten strain by dividing its FFT by the amplitude spectral density.

    Works on a single channel: strain shape (N,), returns (N,).

    The ASD is clipped from below at its median value to avoid dividing by
    very small noise floors at the edges of the sensitive band.

    Args:
        strain: (N,) time-domain strain.
        psd: One-sided PSD estimated on nearby data, shape (N//2+1,).
        freqs: Frequency bins matching *psd*, shape (N//2+1,).
        sample_rate: Samples per second.
        low_hz: Frequencies below this are zeroed in the output.
        high_hz: Frequencies above this are zeroed in the output.

    Returns:
        Whitened strain (N,), float32.
    """
    n = len(strain)
    dt = 1.0 / sample_rate

    # FFT of strain
    strain_fft = rfft(strain)
    f_bins = rfftfreq(n, d=dt)

    # Interpolate PSD onto the strain's frequency grid
    psd_interp = np.interp(f_bins, freqs, psd)

    # Clip ASD floor at median to prevent amplifying noise outside the band
    asd = np.sqrt(psd_interp)
    asd = np.clip(asd, np.median(asd) * 1e-3, None)

    # Whiten in frequency domain
    whitened_fft = strain_fft / asd

    # Zero out frequencies outside the sensitive band
    mask = (f_bins < low_hz) | (f_bins > high_hz)
    whitened_fft[mask] = 0.0

    # Back to time domain, normalize by sqrt(sample_rate) for unit variance
    whitened = irfft(whitened_fft, n=n)
    whitened /= np.sqrt(sample_rate)

    return whitened.astype(np.float32)


def preprocess_strain(
    strain_h1: np.ndarray,
    strain_l1: np.ndarray,
    psd_h1: np.ndarray,
    psd_l1: np.ndarray,
    psd_freqs: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    low_hz: float = 20.0,
    high_hz: float = 2048.0,
    tukey_alpha: float = 0.4,
) -> np.ndarray:
    """Full preprocessing pipeline for a single event.

    1. Apply Tukey window to suppress edge artefacts
    2. Whiten each detector strain using its PSD
    3. Bandpass 20–2048 Hz

    Args:
        strain_h1: (N,) raw H1 strain.
        strain_l1: (N,) raw L1 strain.
        psd_h1: (M,) H1 PSD (Welch estimate from off-source data).
        psd_l1: (M,) L1 PSD.
        psd_freqs: (M,) frequency bins for both PSDs.
        sample_rate: Samples per second.
        low_hz: Bandpass lower cutoff.
        high_hz: Bandpass upper cutoff.
        tukey_alpha: Tukey window taper fraction.

    Returns:
        Float32 array of shape (2, N) — stacked H1/L1 whitened strain.
    """
    n = len(strain_h1)
    win = tukey_window(n, alpha=tukey_alpha)

    h1 = whiten(strain_h1 * win, psd_h1, psd_freqs, sample_rate, low_hz, high_hz)
    l1 = whiten(strain_l1 * win, psd_l1, psd_freqs, sample_rate, low_hz, high_hz)

    h1 = bandpass(h1, low_hz, high_hz, sample_rate)
    l1 = bandpass(l1, low_hz, high_hz, sample_rate)

    return np.stack([h1, l1], axis=0)   # (2, N)
