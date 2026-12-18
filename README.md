# 1D Viscous Burgers' Equation: Classical Solvers vs. SciML Benchmark

> **Status:** Work in Progress — Ground truth solver, Finite Difference Method (FDM) baseline, and Pure Neural Network benchmarks are complete. Physics-Informed Neural Network (PINN) implementation is currently in progress.

## Overview
This repository benchmarks classical numerical fluid solvers against data-driven and physics-informed deep learning architectures on the **1D Viscous Burgers' Equation**:

$$\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2}, \quad x \in [-1, 1], \quad t \in [0, 1]$$

with viscosity $\nu = \frac{0.01}{\pi}$, initial condition $u(x, 0) = -\sin(\pi x)$, and homogeneous Dirichlet boundary conditions $u(-1, t) = u(1, t) = 0$.

The study evaluates the **speed vs. accuracy trade-off** across three approaches:
1. **Upwind Finite Difference Method (FDM):** Classical numerical solver evaluated across multiple spatial grid resolutions (`nx = 51, 101, 251, 501`).
2. **Pure Neural Network (MLP):** Data-driven deep learning model trained on sampled $(x, t, u)$ points without explicit PDE constraints.
3. **Physics-Informed Neural Network (PINN):** *(In Progress)* Neural network trained via automatic differentiation (`torch.autograd`) to satisfy the governing PDE, initial condition, and boundary conditions without interior training data.

---

## Project Structure

```text
├── data/                   # Local simulation outputs & model weights (gitignored)
│   ├── ground_truth.npz    # High-resolution reference solution (nx = 2001)
│   └── pure_nn.pt          # Saved Pure NN model weights
├── src/
│   ├── ground_truth.py     # Generates high-resolution reference data (nx = 2001)
│   ├── math_solver.py      # Benchmarks upwind FDM across coarse-to-fine grids
│   ├── train_nn.py         # Trains and benchmarks the Pure MLP baseline
│   └── train_pinn.py       # (In Progress) PINN implementation and benchmark
├── .gitignore
├── requirements.txt
└── README.md