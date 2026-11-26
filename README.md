<p align="center">
  <img src="docs/assets/vectorsweep-3d-hero.svg" alt="VectorSweep 3D Isometric GPU/Numba/NumPy Hero" width="100%" />
</p>

<h1 align="center">VectorSweep</h1>

<p align="center">
  <strong>Zero-loop, 3-tier hardware-accelerated quantitative strategy parameter sweep engine (CuPy CUDA 12 → Numba Parallel JIT → NumPy).</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Peak%20Measured-31.34M%20Evals%2Fs-65a30d?style=for-the-badge&logo=nvidia&logoColor=white" alt="31.34M Evaluations/s" />
  <img src="https://img.shields.io/badge/Pytest-11%20%2F%2011%20Passing-15803d?style=for-the-badge&logo=pytest&logoColor=white" alt="11/11 Pytest Passing" />
  <img src="https://img.shields.io/badge/Core%20Engine-4%2C051%20LOC%20Python-0284c7?style=for-the-badge&logo=python&logoColor=white" alt="4051 LOC Python" />
  <img src="https://img.shields.io/badge/Precision-Decimal--28%20Grids-9333ea?style=for-the-badge" alt="Decimal-28 Precision" />
</p>

---

## Why VectorSweep?

Evaluating thousands of `(buy_above, sell_below, stop_loss, target_1..5)` parameter hypotheses across intraday ticks in standard Python loops creates severe GIL and allocation bottlenecks. **VectorSweep** eliminates per-variant loops completely:

- **Automatic 3-Tier Compute Fallback (`vectorsweep.py`, `gpu_sweep.py`):** Probes CUDA device availability at import for **CuPy GPU VRAM** kernels, falls back transparently to LLVM-compiled **`@njit(parallel=True, fastmath=True)` Numba CPU** kernels, and falls back to **NumPy** array broadcasting when neither GPU nor LLVM is installed.
- **28-Digit `Decimal` Grid Construction (`gen_x_values`):** Eliminates cumulative `float64` step drift when generating `1,000` to `32,000+` strategy candidate points.
- **Memory-Engineered Level Arrays:** Allocates `buy_above[N]`, `sell_below[N]`, `sl_buy[N]`, `sl_sell[N]`, and `T1..T5[N]` once (`~11 MB` total across `38` symbols × `32,000` variants in GPU `float32` layout) and evaluates entries/exits via vectorised boolean masks.

---

## Measured Throughput & Latency Telemetry

<p align="center">
  <a href="docs/screenshots/01_measured_benchmark.png">
    <img src="docs/screenshots/01_measured_benchmark.png" alt="VectorSweep Measured Python 3.13 Numba JIT Benchmark" width="100%" />
  </a>
</p>

*Measured locally on Python 3.13.3 (`vectorsweep.SweepEngine`, active backend: `numba` JIT) across `390` session ticks (`12,480,000` variant-tick evaluations in `505.46 ms`, peaking at `31.34M evals/s` on `10,000` variants).*

---

## 3D SIMD Compute Pipeline

<p align="center">
  <img src="docs/assets/compute-pipeline-3d.svg" alt="VectorSweep 3D Isometric Parameter Sweep Dataflow" width="100%" />
</p>

## 3D Structure-of-Arrays (SoA) Memory &amp; Dispatch Internals

<p align="center">
  <img src="docs/assets/cuda-memory-coalescing-3d.svg" alt="VectorSweep 3D SoA Memory Coalescing and 3-Tier Parallel Execution" width="100%" />
</p>

### Skills Applied &amp; Engineering Learnings

| Skill Area | Implemented Techniques &amp; Modules | Key Engineering Takeaway |
| :--- | :--- | :--- |
| **GPU &amp; LLVM Parallelism** | CuPy CUDA 12 (`gpu_sweep.py`), Numba `@njit(parallel=True, fastmath=True)` (`vectorsweep.py`), NumPy broadcasting | Moving from AoS object iteration to contiguous SoA arrays (`~11 MB` across 38 symbols × 32K variants) eliminates Python GIL overhead and scales smoothly across hardware tiers (`31.34M evals/s` peak on Numba). |
| **Numerical Stability** | Python `decimal.Decimal` with `getcontext().prec = 28` (`gen_x_values`) | Accumulating `float64` step sizes such as `1e-6` drifts off the exact grid over thousands of steps; exact `Decimal` grid generation followed by final cast guarantees monotonic, reproducible boundaries. |
| **Algorithmic Simulation** | Intraday X-multiplier entry, T1..T5 targets, stop-loss exits, peak-retreat trailing rules (`sweep_core.py`) | Encoding strategy state via vectorised boolean state masks allows simultaneous P&amp;L and trade-count tracking across tens of thousands of candidate parameters. |
| **Software Packaging &amp; Testing** | Standalone/package dual imports + `pytest` invariance suite (`test_vectorsweep.py`, `11/11` passing) | Testing grid endpoints, flat-price invariance, target/SL asymmetry, and composite ranking verifies correctness independent of whichever compute tier runs. |

---

## Program Structure

```text
VectorSweep/
├── vectorsweep.py        # Public SweepEngine, SweepConfig, SweepResult & 3-tier auto-detect (501 lines)
├── sweep_core.py         # Full production intraday level/retreat/target simulation core (1,915 lines)
├── gpu_sweep.py          # CuPy CUDA 12 / Numba parallel JIT batched multi-symbol kernels (663 lines)
├── x.py                  # Multi-scanner 147K variant grid aggregator & composite scoring (859 lines)
├── test_vectorsweep.py   # 11 unit & invariance tests covering grid monotonicity, flat ticks, targets & ranking (113 lines)
├── requirements.txt      # Core numpy + optional numba / cupy-cuda12x tiers
└── docs/
    ├── assets/           # Animated 3D isometric SVGs (vectorsweep-3d-hero.svg, compute-pipeline-3d.svg, cuda-memory-coalescing-3d.svg)
    └── screenshots/      # Measured benchmark telemetry visual (01_measured_benchmark.png)
```

---

## Quick Start & Testing

```bash
pip install -r requirements.txt
pytest test_vectorsweep.py -v    # 11 / 11 passing
```

```python
from vectorsweep import SweepConfig, SweepEngine

cfg = SweepConfig(
    x_min=0.005, x_max=0.020, x_step=0.0001,
    budget=100_000, brokerage_per_side=10.0,
)
results = SweepEngine(cfg).run(price_series=prices)
best = results[0]  # ranked descending by composite score / net_pnl
print(f"Best X={best.x_val:.5f}  Net PnL=₹{best.net_pnl:,.2f}  Trades={best.trade_count}")
```
