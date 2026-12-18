# 1D Viscous Burgers' Equation: Classical Solvers vs. SciML Benchmark

A reproducible benchmark comparing classical **Upwind Finite Difference Methods (FDM)** against **data-driven (Pure NN)** and **physics-informed (PINN)** deep learning architectures on the **1D Viscous Burgers' Equation**.

## Problem Formulation

$$\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2}, \quad x \in [-1, 1], \quad t \in [0, 1]$$

* **Viscosity:** $\nu = \frac{0.01}{\pi}$
* **Initial Condition:** $u(x, 0) = -\sin(\pi x)$
* **Boundary Conditions:** $u(-1, t) = u(1, t) = 0$

The steepening shockwave near $x = 0$ provides a classic testbed for evaluating the **speed vs. accuracy trade-off** and optimization behavior of Scientific Machine Learning (SciML) models relative to classical grid-based solvers.

---

## Methods Compared

1. **Upwind Finite Difference Method (FDM):** Classical explicit numerical solver benchmarked across spatial resolutions `nx = 51, 101, 251, 501` against a high-resolution `nx = 2001` ground-truth reference.
2. **Pure Neural Network (MLP):** 4-layer MLP (`64` neurons/layer, `Tanh` activations) trained via supervised MSE loss on interior `(x, t, u)` data for 5,000 Adam epochs.
3. **Physics-Informed Neural Network (PINN):** Identical 4×64 `Tanh` architecture trained with **zero interior simulation data**, using `torch.autograd` to enforce the PDE residual along with initial and boundary conditions:
   * **Adam only:** 5,000 first-order optimization epochs.
   * **Adam + L-BFGS:** 5,000 Adam epochs followed by 500 second-order L-BFGS fine-tuning iterations (`strong_wolfe` line search).

---

## Final Benchmark Results ($t = 1.0$, CPU)

| Method | Resolution / Setup | Upfront Training | Inference Time | Relative $L_2$ Error |
| :--- | :--- | :--- | :--- | :--- |
| **FDM (Coarse)** | `nx = 51` | 0 s | 2.706 ms | 0.050429 |
| **FDM (Low-Med)** | `nx = 101` | 0 s | 4.077 ms | 0.049204 |
| **FDM (Medium)** | `nx = 251` | 0 s | 13.333 ms | 0.029146 |
| **FDM (Fine)** | `nx = 501` | 0 s | 42.248 ms | 0.014664 |
| **Pure NN (MLP)** | 4×64 `Tanh` (data-driven) | 136.20 s | 1.932 ms | 0.028192 |
| **PINN (Adam only)** | 4×64 `Tanh` (PDE-only) | 779.65 s | 1.850 ms | 0.263815 |
| **PINN (Adam + L-BFGS)** | 4×64 `Tanh` (PDE-only) | 888.00 s | 1.988 ms | 0.052452 |

### Key Takeaways
* **Speed–Accuracy Advantage:** Pure NN outperformed the `nx = 251` FDM baseline in accuracy (`0.0282` vs. `0.0291`) while running **~6.9× faster** at inference (`1.932 ms` vs. `13.333 ms`) across all 2,001 spatial points simultaneously (breaking even on training cost after ~11,950 queries).
* **Second-Order Optimization Is Essential for Shocks:** Adding L-BFGS fine-tuning reduced the zero-data PINN's Relative $L_2$ Error by **~5×** (`0.2638` → `0.0525`) with only ~108 seconds of additional training time, nearly matching coarse FDM (`nx = 51`) accuracy at faster inference (`1.988 ms` vs. `2.706 ms`).

---

## Visual Comparisons

![Shockwave Comparison at t = 1.0](figures/shockwave_comparison.png)

![Speed vs. Accuracy Pareto Trade-Off](figures/speed_vs_accuracy.png)

---

## Project Structure

```text
├── data/                   # Local simulation outputs & model weights (gitignored)
│   ├── ground_truth.npz    # High-resolution reference solution (nx = 2001)
│   ├── pure_nn.pt          # Trained Pure NN checkpoint
│   └── pinn_lbfgs.pt       # Trained PINN (Adam + L-BFGS) checkpoint
├── figures/                # Generated benchmark plots
│   ├── shockwave_comparison.png
│   └── speed_vs_accuracy.png
├── src/
│   ├── ground_truth.py     # Generates high-resolution reference data (nx = 2001)
│   ├── math_solver.py      # Benchmarks upwind FDM across coarse-to-fine grids
│   ├── train_nn.py         # Trains and benchmarks the Pure MLP baseline
│   ├── train_pinn.py       # Trains and benchmarks the PINN (Adam + L-BFGS)
│   └── evaluate.py         # Generates shockwave overlay and Pareto plots
├── .gitignore
├── requirements.txt
└── README.md

```

---

## Installation, Data Generation & How to Run

### 1. Prerequisites & Libraries

This project requires **Python 3.9+** and the packages listed in `requirements.txt`:

* `numpy` — Vectorized finite difference solvers and numerical error metrics
* `torch` — Neural network training, automatic differentiation (`autograd`), and inference timing
* `matplotlib` — Visualization of shockwave profiles and benchmark comparisons

### 2. Environment Setup

Clone the repository, create a virtual environment, and install the dependencies:

```bash
git clone [https://github.com/mmehemmed/burgers-sciml-benchmark.git](https://github.com/mmehemmed/burgers-sciml-benchmark.git)
cd burgers-sciml-benchmark
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

```

### 3. Generate the Ground Truth Dataset (Required First Step)

Because `data/ground_truth.npz` (~243 MB) exceeds GitHub's file size limit, the `data/` folder is excluded from Git. Generate the reference solution locally before running any benchmarks:

```bash
mkdir -p data
python src/ground_truth.py

```

*Expected output:* Creates `data/ground_truth.npz` (`15,916` time steps × `2,001` spatial grid points) and prints `any NaN? False`.

### 4. Run the Benchmarks

Once `data/ground_truth.npz` exists, run each script independently:

* **Classical Finite Difference Baseline (FDM):**
```bash
python src/math_solver.py

```


* **Pure Data-Driven Neural Network (MLP):**
```bash
python src/train_nn.py

```


* **Physics-Informed Neural Network (PINN):**
```bash
python src/train_pinn.py

```



### 5. Generate Evaluation Plots

```bash
python src/evaluate.py

```

*Expected output:* Saves `figures/shockwave_comparison.png` and `figures/speed_vs_accuracy.png`.

```

```