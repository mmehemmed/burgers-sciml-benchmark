import time
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

nu = 0.01 / np.pi  # Same viscosity as ground truth

# Exact same network architecture as PureNN for a fair benchmark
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
        # Concatenate separate x and t column tensors into (N, 2)
        xt = torch.cat([x, t], dim=1)
        return self.net(xt)

# Physics Loss Function (uses PyTorch autograd to check Burgers' equation)
def physics_residual(model, x, t):
    u = model(x, t)
    
    # First derivatives du/dt and du/dx
    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    
    # Second derivative d2u/dx2 (derivative of u_x with respect to x)
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    
    # Burgers' PDE residual: should equal 0 everywhere if physics is obeyed
    residual = u_t + u * u_x - nu * u_xx
    return residual

model = PINN().to(device)
print("PINN architecture and autograd physics engine ready.")


# Generate Training Points (NO interior ground-truth data used!)
# Initial Condition (t = 0): 200 points across [-1, 1]
N_ic = 200
x_ic = torch.linspace(-1.0, 1.0, N_ic, device=device).view(-1, 1)
t_ic = torch.zeros_like(x_ic)
u_ic = -torch.sin(np.pi * x_ic)

# Boundary Conditions (x = -1 and x = +1): 100 points per wall
N_bc = 200
t_bc = torch.rand(N_bc, 1, device=device)
x_bc = torch.cat([
    -torch.ones(N_bc // 2, 1, device=device),
    torch.ones(N_bc // 2, 1, device=device)
], dim=0)
u_bc = torch.zeros_like(x_bc)

# Collocation Points (inside domain for physics residual): 10,000 points
N_f = 10000
x_f = (torch.rand(N_f, 1, device=device) * 2.0 - 1.0).requires_grad_(True)
t_f = torch.rand(N_f, 1, device=device).requires_grad_(True)

# Optimizer and Training Loop
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
epochs = 5000

train_start = time.perf_counter()

for epoch in range(1, epochs + 1):
    optimizer.zero_grad()

    # Data losses on edges (start time + walls)
    loss_ic = torch.mean((model(x_ic, t_ic) - u_ic) ** 2)
    loss_bc = torch.mean((model(x_bc, t_bc) - u_bc) ** 2)

    # Physics loss inside the pipe
    f_pred = physics_residual(model, x_f, t_f)
    loss_pde = torch.mean(f_pred ** 2)

    total_loss = loss_ic + loss_bc + loss_pde
    total_loss.backward()
    optimizer.step()

    if epoch % 1000 == 0:
        print(
            f"Epoch {epoch}/{epochs} | Total: {total_loss.item():.6f} "
            f"(IC: {loss_ic.item():.6f}, BC: {loss_bc.item():.6f}, PDE: {loss_pde.item():.6f})"
        )

train_time_sec = time.perf_counter() - train_start

# --- PHASE 2: L-BFGS Fine-Tuning ---
print("\nStarting Phase 2: L-BFGS fine-tuning...")

lbfgs = torch.optim.LBFGS(
    model.parameters(),
    lr=1.0,
    max_iter=500,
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
    loss_pde = torch.mean(f_pred ** 2)

    total_loss = loss_ic + loss_bc + loss_pde
    total_loss.backward()

    lbfgs_step += 1
    if lbfgs_step % 100 == 0:
        print(
            f"L-BFGS Iter {lbfgs_step} | Total: {total_loss.item():.6f} "
            f"(IC: {loss_ic.item():.6f}, BC: {loss_bc.item():.6f}, PDE: {loss_pde.item():.6f})"
        )
    return total_loss

lbfgs.step(closure)

train_time_sec = time.perf_counter() - train_start

# Inference Benchmark at t = 1.0 against Ground Truth
gt = np.load("data/ground_truth.npz")
x_true = gt["x"]
u_true_final = gt["u"][-1]

x_eval = torch.tensor(x_true, dtype=torch.float32, device=device).view(-1, 1)
t_eval = torch.ones_like(x_eval)

model.eval()
with torch.no_grad():
    infer_start = time.perf_counter()
    u_pred_pinn = model(x_eval, t_eval).cpu().numpy().flatten()
    infer_time_ms = (time.perf_counter() - infer_start) * 1000

rel_l2 = np.linalg.norm(u_pred_pinn - u_true_final) / np.linalg.norm(u_true_final)

# Save under a new name so you keep your Adam-only checkpoint if you want
torch.save(model.state_dict(), "data/pinn_lbfgs.pt")

print("-" * 55)
print(f"Total Training Time (Adam + L-BFGS): {train_time_sec:.2f} s")
print(f"Inference Time:                      {infer_time_ms:.3f} ms")
print(f"Relative L2 Err:                     {rel_l2:.6f}")