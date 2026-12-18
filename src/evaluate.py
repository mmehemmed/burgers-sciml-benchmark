import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from math_solver import run_fdm

os.makedirs("figures", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model definition matching train_nn.py and train_pinn.py
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, xt):
        return self.net(xt)

# Load Ground Truth at t = 1.0
gt = np.load("data/ground_truth.npz")
x_true = gt["x"]
u_true = gt["u"][-1]

# Run Coarse FDM (nx = 51) for visual comparison
x_fdm51, u_fdm51, _ = run_fdm(51)

# Load Pure NN & PINN (Adam + L-BFGS) predictions at t = 1.0
xt_eval = torch.tensor(
    np.column_stack([x_true, np.ones_like(x_true)]),
    dtype=torch.float32,
    device=device
)

pure_nn = MLP().to(device)
pure_nn.load_state_dict(torch.load("data/pure_nn.pt", map_location=device))
pure_nn.eval()

pinn = MLP().to(device)
pinn.load_state_dict(torch.load("data/pinn_lbfgs.pt", map_location=device))
pinn.eval()

with torch.no_grad():
    u_pure_nn = pure_nn(xt_eval).numpy().flatten()
    u_pinn = pinn(xt_eval).numpy().flatten()

# --- FIGURE 1: Shockwave Overlay + Zoom ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(x_true, u_true, "k-", linewidth=2.2, label="Ground Truth (nx=2001)")
ax1.plot(x_fdm51, u_fdm51, "--", color="tab:orange", linewidth=1.6, label="FDM (nx=51)")
ax1.plot(x_true, u_pure_nn, ":", color="tab:blue", linewidth=2.0, label="Pure NN (MLP)")
ax1.plot(x_true, u_pinn, "-.", color="tab:green", linewidth=1.8, label="PINN (Adam + L-BFGS)")
ax1.set_title("1D Burgers' Solution at t = 1.0")
ax1.set_xlabel("Position x")
ax1.set_ylabel("Velocity u(x, 1.0)")
ax1.grid(alpha=0.3)
ax1.legend()

# Zoom around the shockwave at x = 0
ax2.plot(x_true, u_true, "k-", linewidth=2.2, label="Ground Truth")
ax2.plot(x_fdm51, u_fdm51, "o--", color="tab:orange", markersize=4, linewidth=1.4, label="FDM (nx=51)")
ax2.plot(x_true, u_pure_nn, ":", color="tab:blue", linewidth=2.0, label="Pure NN")
ax2.plot(x_true, u_pinn, "-.", color="tab:green", linewidth=1.8, label="PINN (Adam + L-BFGS)")
ax2.set_xlim(-0.15, 0.15)
ax2.set_title("Zoom: Shockwave Steepness (x ∈ [-0.15, 0.15])")
ax2.set_xlabel("Position x")
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/shockwave_comparison.png", dpi=200)
plt.close()

# --- FIGURE 2: Speed vs. Accuracy Pareto Plot ---
labels = ["FDM (51)", "FDM (101)", "FDM (251)", "FDM (501)", "Pure NN", "PINN (Adam)", "PINN (Adam+LBFGS)"]
times_ms = [2.706, 4.077, 13.333, 42.248, 1.932, 1.850, 1.988]
errors = [0.050429, 0.049204, 0.029146, 0.014664, 0.028192, 0.263815, 0.052452]
colors = ["tab:orange", "tab:orange", "tab:orange", "tab:orange", "tab:blue", "tab:red", "tab:green"]

plt.figure(figsize=(8, 5.5))
for lbl, t_ms, err, c in zip(labels, times_ms, errors, colors):
    plt.scatter(t_ms, err, s=110, color=c, edgecolors="black", zorder=3)
    plt.annotate(lbl, (t_ms, err), xytext=(8, 5), textcoords="offset points", fontsize=9)

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Inference Runtime (ms, log scale)")
plt.ylabel("Relative L2 Error (log scale)")
plt.title("Speed vs. Accuracy Trade-Off (CPU, t = 1.0)")
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("figures/speed_vs_accuracy.png", dpi=200)
plt.close()

print("Saved figures/shockwave_comparison.png and figures/speed_vs_accuracy.png")