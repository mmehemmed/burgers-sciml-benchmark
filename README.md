# When Huber Helps: $L^2$ vs. Huber-Loss PINNs on the 1D Viscous Burgers' Equation

Reproducible benchmark code, multi-seed diagnostic logs, and evaluation scripts for **"When Huber Helps: Shock Accuracy of $L^2$ and Huber-Loss PINNs on the 1D Viscous Burgers' Equation"** (*Mehemmed Mirzaliyev and Xaliq Ehmedov, Azerbaijan Technical University*).

We compare classical explicit upwind finite differences (FDM), a supervised multilayer perceptron (**Pure NN**), and unsupervised physics-informed neural networks (**PINNs**) trained with either squared ($L^2$) or Huber ($c = 0.1$) PDE residual penalties across three viscosity regimes ($\nu \in \{0.01/\pi, 10^{-3}, 5 \times 10^{-4}\}$) and $n = 5$ random seeds per configuration against high-accuracy Gauss–Hermite Cole–Hopf reference solutions.

![Multi-Seed PINN Benchmark Summary](figures/multi_seed_benchmark.png)

---

## Key Findings

- **Moderate Viscosity ($\nu = 0.01/\pi \approx 3.18 \times 10^{-3}$):** Two-stage Adam + L-BFGS optimization reaches sub-percent relative $L^2$ error across all seeds (`0.0029 ± 0.0015` for Huber vs. `0.0034 ± 0.0017` for $L^2$ at $t = 1.0$), outperforming the supervised Pure NN (`0.0079`) and a $501$-point upwind FDM grid (`0.0222`) with under `1 ms` GPU inference.
- **Intermediate Viscosity ($\nu = 10^{-3}$):** Standard $L^2$ loss suffers from early shock-smearing outliers ($\ell/\ell^* = 24.15 \pm 51.84$ at $t = 0.50$) and large seed variance. Huber ($c = 0.1$) forms crisp viscous $\tanh$ shocks on every seed ($\rho_s \in [0.9774, 0.9999]$), reduces mean $t = 1.0$ shock position drift by **58.5%** (`0.0271` vs. `0.0654`), and lowers mean relative $L^2$ error by **29.0%–46.0%**, though unsupervised PINNs remain `6.6–9.3×` less accurate than $n_x = 501$ FDM (`0.0533`).
- **Low Viscosity ($\nu = 5 \times 10^{-4}$) & Shock-Drift Scaling:** Under a fixed uniform budget of $N_f = 10{,}000$ collocation points, Huber sharpens early shock formation at $t = 0.50$ (exploratory `p = 0.008` on width and shape), while terminal global $L^2$ error across all $n = 20$ low-viscosity runs ($\nu \le 10^{-3}$) is governed by Rankine–Hugoniot shock drift ($\varepsilon_{L^2} \propto \sqrt{|x_\theta - x_s|}$, **Pearson $r = 0.9984$**).

---

## Repository Structure

```text
burgers-sciml-benchmark/
├── src/
│   ├── ground_truth.py       # Log-sum-exp Gauss-Hermite Cole-Hopf solver
│   ├── math_solver.py        # Conservative Godunov upwind FDM baseline
│   ├── train_nn.py           # Supervised Pure NN baseline (4x64 tanh MLP)
│   ├── train_pinn.py         # Unsupervised PINN (L2 & Huber c=0.1, Adam + L-BFGS)
│   ├── evaluate.py           # Single-run plots + --aggregate diagnostics
│   └── run_sweep.py          # Full multi-viscosity, multi-seed runner
├── data/
│   ├── all_runs.csv          # Raw metrics across 30 PINNs x 3 snapshots (90 rows)
│   ├── summary_mean_std.csv  # Aggregated mean ± sample SD (ddof=1) table (18 rows)
│   └── sweep_results.txt     # Complete training, timing, and evaluation log
├── figures/
│   ├── sweep_benchmark_summary.png
│   ├── shockwave_comparison.png
│   ├── error_heatmaps.png
│   └── time_snapshots.png
├── .gitignore
└── README.md
```

---

## Setup and Installation

Clone the repository, create a Python virtual environment, and install the required packages:

```bash
git clone https://github.com/mmehemmed/burgers-sciml-benchmark.git
cd burgers-sciml-benchmark
python -m venv .venv
source .venv/bin/activate
pip install torch numpy scipy pandas matplotlib seaborn
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

---

## Reproducing the Experiments

### 1. Single Viscosity and Seed

Run each stage sequentially for a chosen viscosity (for example, $\nu = 0.001$) and random seed:

```bash
# 1. Generate Cole-Hopf reference grid
python src/ground_truth.py 0.001

# 2. Run classical FDM and supervised Pure NN baselines
python src/math_solver.py --nu 0.001
python src/train_nn.py

# 3. Train L2 and Huber PINNs (Adam + L-BFGS)
python src/train_pinn.py --nu 0.001 --loss l2 --seed 0
python src/train_pinn.py --nu 0.001 --loss huber --seed 0

# 4. Generate diagnostic table and figures
python src/evaluate.py --seed 0
```

### 2. Full Multi-Viscosity, Multi-Seed Sweep

To run all three viscosities and five seeds, then aggregate the results on the refined $n_x = 20{,}001$ ($\Delta x = 10^{-4}$) grid:

```bash
python src/run_sweep.py
python src/evaluate.py --aggregate
```

This evaluates all 30 saved `pinn_lbfgs_*_nu*_seed*.pt` checkpoints against 256-node Gauss–Hermite Cole–Hopf quadrature and writes `data/all_runs.csv` and `data/summary_mean_std.csv`.

---

## Summary Benchmark Results ($t = 1.0$)

PINN metrics report `mean ± sample SD` (`ddof = 1`, $n = 5$ seeds) evaluated on the refined $n_x = 20{,}001$ Cole–Hopf grid:

| Viscosity $\nu$ | Method | Train Time (s) | Infer / Solve (ms) | Rel. $L^2$ ($t = 1.0$) | Pos. Err. $\|x_\theta - x_s\|$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **$0.01/\pi$** | FDM ($n_x = 501$, CPU) | — | `42.88` | `0.0222` | `0.0000` |
| | Pure NN (Supervised, GPU) | `19.18` | `0.78` | `0.0079` | `0.0000` |
| | PINN ($L^2$, GPU) | `308.2 ± 21.6` | `0.78 ± 0.25` | `0.0034 ± 0.0017` | `0.0002 ± 0.0001` |
| | **PINN (Huber, GPU)** | `293.6 ± 18.5` | `0.91 ± 0.22` | **`0.0029 ± 0.0015`** | `0.0002 ± 0.0001` |
| **$10^{-3}$** | FDM ($n_x = 501$, CPU) | — | `27.66` | `0.0533` | `0.0020` |
| | **Pure NN (Supervised, GPU)** | `19.05` | `0.74` | **`0.0111`** | `0.0000` |
| | PINN ($L^2$, GPU) | `340.5 ± 90.7` | `0.90 ± 0.24` | `0.4937 ± 0.3879` | `0.0654 ± 0.0774` |
| | PINN (Huber, GPU) | `408.8 ± 12.7` | `0.79 ± 0.16` | `0.3505 ± 0.1589` | `0.0271 ± 0.0204` |
| **$5 \times 10^{-4}$** | FDM ($n_x = 501$, CPU) | — | `25.70` | `0.0648` | `0.0020` |
| | **Pure NN (Supervised, GPU)** | `18.47` | `1.19` | **`0.0342`** | `0.0010` |
| | PINN ($L^2$, GPU) | `297.0 ± 62.0` | `1.00 ± 0.28` | `0.3814 ± 0.2393` | `0.0341 ± 0.0395` |
| | PINN (Huber, GPU) | `348.4 ± 94.9` | `0.99 ± 0.27` | `0.3679 ± 0.2856` | `0.0360 ± 0.0491` |

*(Replacing non-conservative $u \partial_x u$ upwinding with a conservative Godunov flux $\partial_x(\frac{1}{2}u^2)$ in `src/math_solver.py` further reduces $n_x = 501$ FDM relative $L^2$ error to `0.0160`, `0.0296`, and `0.0411` across the three viscosities.)*

---

## Citation

If you use this benchmark or code in your research, please cite:

```bibtex
@article{mirzaliyev2026huber,
  title   = {When Huber Helps: Shock Accuracy of {$L^2$} and Huber-Loss {PINNs} on the 1D Viscous {Burgers'} Equation},
  author  = {Mirzaliyev, Mehemmed and Ehmedov, Xaliq},
  year    = {2026},
  note    = {Preprint, Azerbaijan Technical University}
}
```