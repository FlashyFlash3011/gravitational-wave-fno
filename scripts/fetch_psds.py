"""Download O3a H1 and L1 PSDs from GWOSC and save to checkpoints/psds.npz.

Requires: gwpy>=3.0  (install with `pip install 'gw-fno[gw]'`)

Usage:
    python scripts/fetch_psds.py [--output checkpoints/psds.npz]
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

# Add repo root to path so gw_fno is importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

# O3a representative GPS times (quiet background segments)
# H1 and L1 both online, low-noise
_H1_GPS = 1253977219   # 2019-09-30 UTC
_L1_GPS = 1253977219
_DURATION = 512        # seconds of data for Welch estimate


def fetch_psds(output: str = "checkpoints/psds.npz") -> None:
    try:
        from gwpy.timeseries import TimeSeries
    except ImportError:
        print("gwpy is required. Install with: pip install 'gw-fno[gw]'")
        sys.exit(1)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Fetching H1 strain from GWOSC...")
    h1_ts = TimeSeries.fetch_open_data("H1", _H1_GPS, _H1_GPS + _DURATION, verbose=True)

    print("Fetching L1 strain from GWOSC...")
    l1_ts = TimeSeries.fetch_open_data("L1", _L1_GPS, _L1_GPS + _DURATION, verbose=True)

    print("Computing PSDs via Welch method...")
    h1_psd = h1_ts.psd(fftlength=4, overlap=2, window="hann")
    l1_psd = l1_ts.psd(fftlength=4, overlap=2, window="hann")

    freqs = np.array(h1_psd.frequencies.value, dtype=np.float64)
    psd_h1 = np.array(h1_psd.value, dtype=np.float64)
    psd_l1 = np.array(l1_psd.value, dtype=np.float64)

    np.savez(output_path, freqs=freqs, psd_h1=psd_h1, psd_l1=psd_l1)
    print(f"Saved PSDs to {output_path}  (freqs shape: {freqs.shape})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch O3 PSDs from GWOSC")
    parser.add_argument(
        "--output", default="checkpoints/psds.npz",
        help="Output path for the PSD .npz file (default: checkpoints/psds.npz)",
    )
    args = parser.parse_args()
    fetch_psds(args.output)


if __name__ == "__main__":
    main()
