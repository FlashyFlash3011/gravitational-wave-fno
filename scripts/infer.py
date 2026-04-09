"""CLI for single-event GW parameter estimation.

Supports three input modes:
  1. Known GWTC event by name (downloads strain from GWOSC via gwpy)
  2. Local HDF5 dataset index
  3. Raw numpy .npy files for H1 and L1 strain

Usage:
    # Real LIGO event from GWOSC
    python scripts/infer.py --event GW150914

    # From local HDF5 dataset (sample index 42 of validation split)
    python scripts/infer.py --hdf5 data/bbh_dataset.h5 --split val --index 42

    # From raw strain files
    python scripts/infer.py --h1 h1.npy --l1 l1.npy --gps-time 1126259462.4

    # Override checkpoint/conformal paths
    python scripts/infer.py --event GW150914 \\
        --model checkpoints/best.pt \\
        --conformal checkpoints/conformal.npz
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_SOLARIS_ROOT = Path(__file__).resolve().parents[2] / "Solaris"
if str(_SOLARIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOLARIS_ROOT))

import numpy as np
from solaris.utils import get_logger

from gw_fno.inference import GWInference
from gw_fno.data.preprocess import SAMPLE_RATE, N_SAMPLES

log = get_logger(__name__)

# GPS times and durations for known GWTC events
_KNOWN_EVENTS: dict[str, tuple[float, float]] = {
    "GW150914": (1126259462.4,   4.0),
    "GW151012": (1128678900.4,   4.0),
    "GW151226": (1135136350.6,   4.0),
    "GW170104": (1167559936.6,   4.0),
    "GW170608": (1180922494.5,   4.0),
    "GW170814": (1186741861.5,   4.0),
    "GW170817": (1187008882.4,   4.0),
    "GW190521": (1242442967.4,   4.0),
}


def _fetch_gwosc_strain(
    event: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Download H1+L1 strain for a known event from GWOSC.

    Returns (h1_strain, l1_strain, gps_time).
    """
    try:
        from gwpy.timeseries import TimeSeries
    except ImportError:
        raise ImportError(
            "gwpy is required to fetch GWOSC data. "
            "Install with: pip install 'gw-fno[gw]'"
        )

    gps, duration = _KNOWN_EVENTS[event]
    start = gps - duration / 2
    end   = gps + duration / 2

    log.info(f"Fetching {event} strain from GWOSC (GPS {gps:.1f})...")
    h1 = TimeSeries.fetch_open_data("H1", start, end, sample_rate=SAMPLE_RATE)
    l1 = TimeSeries.fetch_open_data("L1", start, end, sample_rate=SAMPLE_RATE)
    return np.array(h1.value, dtype=np.float32), np.array(l1.value, dtype=np.float32), gps


def main() -> None:
    parser = argparse.ArgumentParser(description="GW parameter estimation")

    # Input source (mutually exclusive)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--event", choices=list(_KNOWN_EVENTS),
                     help="GWTC event name (downloads from GWOSC)")
    src.add_argument("--hdf5", metavar="PATH",
                     help="Path to local HDF5 dataset")
    src.add_argument("--h1", metavar="PATH",
                     help="Path to H1 strain .npy file")

    parser.add_argument("--l1",  metavar="PATH", help="Path to L1 strain .npy file")
    parser.add_argument("--split", default="val", choices=["train", "val", "cal"],
                        help="Split to use with --hdf5")
    parser.add_argument("--index", type=int, default=0,
                        help="Sample index within the split for --hdf5")
    parser.add_argument("--gps-time", type=float, default=None,
                        help="GPS time of the event (metadata only)")

    # Model paths
    parser.add_argument("--model",     default="checkpoints/best.pt")
    parser.add_argument("--conformal", default="checkpoints/conformal.npz")
    parser.add_argument("--norm-stats", default="data/norm_stats.npz")
    parser.add_argument("--psds",      default="checkpoints/psds.npz")

    # Output
    parser.add_argument("--corner-plot", metavar="PATH", default=None,
                        help="Save corner plot to this path")
    parser.add_argument("--sky-map", metavar="PATH", default=None,
                        help="Save sky map to this path")

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    inference = GWInference.from_local(
        model_path=args.model,
        conformal_path=args.conformal,
        norm_stats_path=args.norm_stats,
        psds_path=args.psds,
    )
    log.info("Model loaded.")

    # ------------------------------------------------------------------
    # Load strain
    # ------------------------------------------------------------------
    gps_time = args.gps_time

    if args.event:
        event = args.event
        h1, l1, gps_time = _fetch_gwosc_strain(event)

    elif args.hdf5:
        import h5py
        from gw_fno.data.dataset import GWDataset, SPLIT_TRAIN, SPLIT_VAL, SPLIT_CAL
        ds = GWDataset(args.hdf5, split=args.split, prior=None)
        item = ds[args.index]
        strain_np = item["strain"].numpy()  # (2, N_SAMPLES) whitened
        # Already whitened — pass through directly by creating dummy PSDs
        h1 = strain_np[0]
        l1 = strain_np[1]
        log.info(f"Loaded sample {args.index} from {args.hdf5} (split={args.split})")

    else:
        if args.l1 is None:
            parser.error("--h1 requires --l1")
        h1 = np.load(args.h1).astype(np.float32)
        l1 = np.load(args.l1).astype(np.float32)

    # ------------------------------------------------------------------
    # Infer
    # ------------------------------------------------------------------
    result = inference.infer(h1, l1, gps_time=gps_time)

    print("\n" + result.summary())

    if args.corner_plot:
        result.corner_plot(args.corner_plot)
        log.info(f"Corner plot saved to {args.corner_plot}")

    if args.sky_map:
        result.sky_map(args.sky_map)
        log.info(f"Sky map saved to {args.sky_map}")


if __name__ == "__main__":
    main()
