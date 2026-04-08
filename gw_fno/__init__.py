"""
gw_fno — Fast gravitational wave parameter estimation.

FNO surrogate + per-parameter conformal prediction for sub-second BBH inference.
Runs on AMD ROCm and NVIDIA CUDA via the Solaris framework.
"""

__version__ = "0.1.0"

from gw_fno.inference import GWInference, GWPosterior, GWPosteriorParam

__all__ = ["GWInference", "GWPosterior", "GWPosteriorParam", "__version__"]
