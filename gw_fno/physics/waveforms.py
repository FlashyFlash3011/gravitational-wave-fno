"""BBH waveform generation and detector projection via PyCBC.

PyCBC is an optional dependency (only needed for dataset generation, not
inference).  All functions raise a clear ImportError if pycbc is absent.
"""

from __future__ import annotations

import math
import numpy as np

__all__ = ["generate_waveform", "project_onto_detectors"]

_PYCBC_MISSING = (
    "pycbc is required for waveform generation. "
    "Install it with: pip install 'gw-fno[gw]'"
)


def generate_waveform(
    mc: float,
    q: float,
    chi_eff: float,
    dl: float,
    iota: float,
    sample_rate: int = 4096,
    f_lower: float = 20.0,
    approximant: str = "IMRPhenomD",
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a BBH waveform using PyCBC.

    Args:
        mc: Chirp mass [M_sun].
        q: Mass ratio m2/m1 ∈ (0, 1].
        chi_eff: Effective aligned spin ∈ [-1, 1].
        dl: Luminosity distance [Mpc].
        iota: Inclination angle [rad].
        sample_rate: Output sample rate [Hz].
        f_lower: Starting frequency [Hz].
        approximant: PyCBC waveform approximant name.

    Returns:
        (hp, hc): plus and cross polarization time series as float32 NumPy
        arrays, both with the same length (zero-padded to a power of 2).
    """
    try:
        from pycbc.waveform import get_td_waveform
    except ImportError as e:
        raise ImportError(_PYCBC_MISSING) from e

    # Convert chirp mass + mass ratio → component masses
    m1, m2 = _mc_q_to_m1m2(mc, q)

    # Split chi_eff equally across both spins (aligned-spin approximation)
    spin1z = chi_eff
    spin2z = chi_eff

    hp_ts, hc_ts = get_td_waveform(
        approximant=approximant,
        mass1=m1,
        mass2=m2,
        spin1z=spin1z,
        spin2z=spin2z,
        distance=dl,
        inclination=iota,
        delta_t=1.0 / sample_rate,
        f_lower=f_lower,
    )

    return np.array(hp_ts, dtype=np.float32), np.array(hc_ts, dtype=np.float32)


def project_onto_detectors(
    hp: np.ndarray,
    hc: np.ndarray,
    ra: float,
    dec: float,
    psi: float,
    tc: float,
    gps_ref: float = 1187008882.4,  # GW170817 merger time as default reference
    sample_rate: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Project h+ / hx onto H1 and L1 detectors.

    Applies antenna pattern factors (F+, Fx) and the inter-detector time
    delay so the output is the strain as each detector would see it.

    Args:
        hp: Plus polarization time series (N,).
        hc: Cross polarization time series (N,).
        ra: Right ascension [rad].
        dec: Declination [rad].
        psi: Polarization angle [rad].
        tc: Merger time offset from gps_ref [s].
        gps_ref: GPS reference time used for sky-position calculations.
        sample_rate: Samples per second.

    Returns:
        (h1_strain, l1_strain): each float32 array of shape (N,).
    """
    try:
        from pycbc.detector import Detector
    except ImportError as e:
        raise ImportError(_PYCBC_MISSING) from e

    gps_merger = gps_ref + tc

    h1_det = Detector("H1")
    l1_det = Detector("L1")

    # Antenna response factors
    fp_h1, fc_h1 = h1_det.antenna_pattern(ra, dec, psi, gps_merger)
    fp_l1, fc_l1 = l1_det.antenna_pattern(ra, dec, psi, gps_merger)

    # Inter-detector time delay (H1 → L1)
    dt_h1_l1 = h1_det.time_delay_from_detector(l1_det, ra, dec, gps_merger)
    dt_samples_h1l1 = int(round(dt_h1_l1 * sample_rate))

    h1_strain = (fp_h1 * hp + fc_h1 * hc).astype(np.float32)
    l1_strain = (fp_l1 * hp + fc_l1 * hc).astype(np.float32)

    # Apply integer-sample time shift to L1
    if dt_samples_h1l1 != 0:
        l1_strain = np.roll(l1_strain, dt_samples_h1l1)

    return h1_strain, l1_strain


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mc_q_to_m1m2(mc: float, q: float) -> tuple[float, float]:
    """Convert chirp mass and mass ratio to component masses.

    m1 >= m2 by convention (q = m2/m1 <= 1).
    """
    eta = q / (1.0 + q) ** 2
    total = mc / eta ** (3.0 / 5.0)
    m1 = total / (1.0 + q)
    m2 = q * m1
    return float(m1), float(m2)
