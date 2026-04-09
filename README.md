# gravitational-wave-fno

Sub-second parameter estimation for gravitational-wave events, built on top of [Solaris](https://github.com/FlashyFlash3011/Solaris). Runs on AMD ROCm and NVIDIA CUDA.

---

## The problem

Every time LIGO detects two black holes merging, figuring out their masses, spins, and distance requires running a Bayesian sampler for 4–12 hours. This is fine for archival analysis, but it's too slow for real-time follow-up (e.g. pointing a telescope at the sky location within minutes of the alert).

This project trains a Fourier Neural Operator on millions of simulated collisions so it can recognize the answer from the strain signal in under 10 ms — without re-running any sampling.

The thing that makes it different from similar tools (DINGO, Jim): the confidence intervals carry a **mathematical guarantee**. Not "our posteriors look good on a test set" — split conformal prediction means that if the interval claims 90% coverage, it actually contains the true value at least 90% of the time, provably. DINGO doesn't do this.

| Method | Time per event | Coverage guarantee |
|--------|---------------|---------------------|
| Bilby + dynesty | 4–12 hours | asymptotic |
| DINGO | ~1 s (point), ~5 min (full posterior) | empirical only |
| **gw-fno** | **~10 ms** | **finite-sample, per-parameter** |

---

## Quick start

```python
from gw_fno import GWInference

# Downloads ~200 MB from Hugging Face on first run, cached after that
model = GWInference.from_pretrained("FlashyFlash3011/gw-fno-bbh-o3")

# Pass raw H1 and L1 strain — 4 seconds at 4096 Hz centred on the merger
result = model.infer(h1_strain, l1_strain, gps_time=1126259462.4)

print(result)
# Parameter             Median     CI lower   CI upper   Unit
# ---------------------------------------------------------------
# Chirp mass             28.30      24.10      33.70   M_sun
# Mass ratio              0.82       0.61       0.97
# Eff. spin               0.03      -0.18       0.24
# Distance               410.0      310.0      540.0   Mpc
# ...
# Inference time: 8.2 ms

result.corner_plot("gw150914_corner.png")
result.sky_map("gw150914_sky.png")
```

---

## Setup

Python 3.11. Uses the [Solaris](https://github.com/FlashyFlash3011/Solaris) venv — ROCm 7.2 for AMD (RDNA4 / RX 9070 series), or standard CUDA PyTorch for NVIDIA.

```bash
# Activate the Solaris environment
source ../Solaris/.venv/bin/activate

# Install this package and its GW-specific dependencies
pip install -e ".[gw]"
```

---

## Training your own model

**1 — Fetch O3 PSDs from GWOSC**
```bash
python scripts/fetch_psds.py
# → checkpoints/psds.npz
```

**2 — Generate the dataset** (50k synthetic BBH injections, ~5 GB)
```bash
python scripts/generate_dataset.py --n-samples 50000
# → data/bbh_dataset.h5
# → data/norm_stats.npz
```

**3 — Train**
```bash
python scripts/train.py
# Config overrides work inline, e.g.:
# python scripts/train.py train.epochs=100 model.fno_layers=4
```

**4 — Calibrate the conformal intervals**
```bash
python scripts/calibrate.py
# → checkpoints/conformal.npz
# → checkpoints/conformal.json  (per-parameter coverage report)
```

**5 — Evaluate**
```bash
python scripts/evaluate.py
# → results/pp_plot.png
# → results/evaluation_summary.json
```

---

## Real LIGO events

Grab any event from GWTC by name — strain is downloaded from GWOSC automatically:

```bash
python scripts/infer.py --event GW150914 \
    --corner-plot gw150914_corner.png \
    --sky-map gw150914_sky.png
```

Supported: GW150914, GW151012, GW151226, GW170104, GW170608, GW170814, GW170817, GW190521.

---

## Architecture

```
Whitened H1+L1 strain [B, 2, 16384]
  ↓
FNO1d  (6 layers, 128 channels, 64 Fourier modes)
  ↓
MultiHeadAttentionPool  (8 heads → 512-dim latent)
  ↓
Regression MLP  (512 → 256 → 128 → 9)
  ↓
GWConformalCalibrator  (per-parameter split conformal prediction)
  ↓
point estimate + guaranteed CI  ×  9 parameters
```

~18M parameters. Trained on 50k synthetic BBH injections injected into O3 noise, IMRPhenomD waveforms, 20–2048 Hz band.

---

## Parameters

| Parameter | Symbol | Prior |
|-----------|--------|-------|
| Chirp mass | Mc | log-uniform [5, 100] M☉ |
| Mass ratio | q | uniform [0.05, 1] |
| Effective spin | χeff | uniform [−1, 1] |
| Luminosity distance | dL | uniform-in-volume [100, 4000] Mpc |
| Inclination | ι | sin prior [0, π] |
| Right ascension | α | uniform [0, 2π] |
| Declination | δ | cos prior [−π/2, π/2] |
| Polarization | ψ | uniform [0, π] |
| Merger time offset | tc | uniform [−0.1, 0.1] s |

---

## Hardware

Built and tested on an AMD RX 9070 XT (RDNA4) with ROCm 7.2. Also works on NVIDIA GPUs and CPU — PyTorch's `torch.cuda` API is identical across backends.

---

## License

Apache 2.0
