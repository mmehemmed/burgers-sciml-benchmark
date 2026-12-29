import time
import numpy as np
import torch
import torch.nn as nn
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--nu", type=float, default=0.01 / np.pi)
parser.add_argument("--loss", type=str, default="l2", choices=["l2", "huber"])
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

SEED = args.seed
LOSS_TYPE = args.loss
HUBER_C = 0.1
nu = args.nu

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PINN(nn.Module):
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

    def forward(self, x, t):
        xt = torch.cat([x, t], dim=1)
        return self.net(xt)

def physics_residual(model, x, t):
    u = model(x, t)
    
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    
    residual = u_t + u * u_x - nu * u_xx
    return residual

def pde_loss_fn(residual):
    if LOSS_TYPE == "l2":
        return torch.mean(residual ** 2)
    abs_r = torch.abs(residual)
    return torch.mean(torch.where(abs_r <= HUBER_C, residual ** 2, 2.0 * HUBER_C * abs_r - HUBER_C ** 2))


model = PINN().to(device)
print("PINN architecture and autograd physics engine ready.")

N_ic = 200
x_ic = torch.linspace(-1.0, 1.0, N_ic, device=device).view(-1, 1)
t_ic = torch.zeros_like(x_ic)
u_ic = -torch.sin(np.pi * x_ic)

N_bc = 200
t_bc = torch.rand(N_bc, 1, device=device)
x_bc = torch.cat([
    -torch.ones(N_bc // 2, 1, device=device),
    torch.ones(N_bc // 2, 1, device=device) 
], dim=0)
u_bc = torch.zeros_like(x_bc)

N_f = 10000
x_f = (torch.rand(N_f, 1, device=device) * 2.0 - 1.0).requires_grad_(True)
t_f = torch.rand(N_f, 1, device=device).requires_grad_(True)

gt = np.load("data/ground_truth.npz")
x_true = gt["x"]
u_true_final = gt["u"][-1]
x_eval = torch.tensor(x_true, dtype=torch.float32, device=device).view(-1, 1)
t_eval = torch.ones_like(x_eval)

tag = f"{LOSS_TYPE}_nu{nu:.5f}_seed{SEED}".replace(".", "p")

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
epochs = 5000

train_start = time.perf_counter()

for epoch in range(1, epochs + 1):
    optimizer.zero_grad()

    loss_ic = torch.mean((model(x_ic, t_ic) - u_ic) ** 2)
    loss_bc = torch.mean((model(x_bc, t_bc) - u_bc) ** 2)
    f_pred = physics_residual(model, x_f, t_f)
    loss_pde = pde_loss_fn(f_pred)

    total_loss = loss_ic + loss_bc + loss_pde
    total_loss.backward()
    optimizer.step()

    if epoch % 1000 == 0:
        print(
            f"Epoch {epoch}/{epochs} | Total: {total_loss.item():.6f} "
            f"(IC: {loss_ic.item():.6f}, BC: {loss_bc.item():.6f}, PDE: {loss_pde.item():.6f})"
        )

if device.type == "cuda":
    torch.cuda.synchronize()
adam_time_sec = time.perf_counter() - train_start

model.eval()
with torch.no_grad():
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_start = time.perf_counter()
    u_pred_adam = model(x_eval, t_eval).cpu().numpy().flatten()
    if device.type == "cuda":
        torch.cuda.synchronize()
    adam_infer_ms = (time.perf_counter() - infer_start) * 1000

adam_rel_l2 = np.linalg.norm(u_pred_adam - u_true_final) / np.linalg.norm(u_true_final)
torch.save(model.state_dict(), f"data/pinn_adam_{tag}.pt")

print("-" * 55)
print(f"Adam Training Time:                  {adam_time_sec:.2f} s")
print(f"Adam Inference Time:                 {adam_infer_ms:.3f} ms")
print(f"Adam Relative L2 Err:                {adam_rel_l2:.6f}")
print("-" * 55)

print("\nStarting Phase 2: L-BFGS fine-tuning...")
model.train()

lbfgs = torch.optim.LBFGS(
    model.parameters(),
    lr=1.0,
    max_iter=5000,
    history_size=50,
    line_search_fn="strong_wolfe"
)

lbfgs_step = 0

def closure():
    global lbfgs_step
    lbfgs.zero_grad()

    loss_ic = torch.mean((model(x_ic, t_ic) - u_ic) ** 2)
    loss_bc = torch.mean((model(x_bc, t_bc) - u_bc) ** 2)
    f_pred = physics_residual(model, x_f, t_f)
    loss_pde = pde_loss_fn(f_pred)

    total_loss = loss_ic + loss_bc + loss_pde
    total_loss.backward()

    lbfgs_step += 1
    if lbfgs_step % 500 == 0:
        print(
            f"L-BFGS Iter {lbfgs_step} | Total: {total_loss.item():.6f} "
            f"(IC: {loss_ic.item():.6f}, BC: {loss_bc.item():.6f}, PDE: {loss_pde.item():.6f})"
        )
    return total_loss

if device.type == "cuda":
    torch.cuda.synchronize()
lbfgs_start = time.perf_counter()
lbfgs.step(closure)
if device.type == "cuda":
    torch.cuda.synchronize()
lbfgs_time_sec = time.perf_counter() - lbfgs_start

total_train_time_sec = adam_time_sec + lbfgs_time_sec

model.eval()
with torch.no_grad():
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_start = time.perf_counter()
    u_pred_pinn = model(x_eval, t_eval).cpu().numpy().flatten()
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_time_ms = (time.perf_counter() - infer_start) * 1000

rel_l2 = np.linalg.norm(u_pred_pinn - u_true_final) / np.linalg.norm(u_true_final)

torch.save(model.state_dict(), f"data/pinn_lbfgs_{tag}.pt")

print("-" * 55)
print(f"Total Training Time (Adam + L-BFGS): {total_train_time_sec:.2f} s")
print(f"Inference Time:                      {infer_time_ms:.3f} ms")
print(f"Relative L2 Err:                     {rel_l2:.6f}")