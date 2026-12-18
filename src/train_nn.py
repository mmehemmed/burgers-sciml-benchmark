import time
import numpy as np
import torch
import torch.nn as nn

# Set random seed so your paper's results are 100% reproducible
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Answer Key
gt = np.load("data/ground_truth.npz")
U_true = gt["u"]  # shape: (15916, 2001)
x_true = gt["x"]  # shape: (2001,)
t_true = gt["t"]  # shape: (15916,)

# Sample 10,000 random (x, t) training pairs from the grid
N_train = 10000
t_idx = np.random.randint(0, len(t_true), size=N_train)
x_idx = np.random.randint(0, len(x_true), size=N_train)

# Stack x and t into shape (10000, 2), and grab matching u into shape (10000, 1)
XT_train = np.column_stack([x_true[x_idx], t_true[t_idx]])
U_train = U_true[t_idx, x_idx].reshape(-1, 1)

# Convert NumPy arrays to PyTorch tensors on our device
xt_tensor = torch.tensor(XT_train, dtype=torch.float32, device=device)
u_tensor = torch.tensor(U_train, dtype=torch.float32, device=device)

# Define Pure Neural Network (2 inputs -> 4 hidden layers of 64 -> 1 output)
class PureNN(nn.Module):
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

model = PureNN().to(device)
print(f"Using device: {device}")
print(f"Training tensor shape: {xt_tensor.shape}, Target shape: {u_tensor.shape}")
print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters())}")


# Loss function and optimizer
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Training loop (timed separately from inference)
epochs = 5000
train_start = time.perf_counter()

for epoch in range(1, epochs + 1):
    optimizer.zero_grad()               # Reset gradients from previous step
    preds = model(xt_tensor)            # Forward pass: AI guesses u(x, t)
    loss = loss_fn(preds, u_tensor)          # Compare guesses against true u_tensor
    loss.backward()                     # Calculate how to adjust weights
    optimizer.step()                    # Update the 12,737 weights

    if epoch % 1000 == 0:
        print(f"Epoch {epoch}/{epochs} | MSE Loss: {loss.item():.6f}")

train_time_sec = time.perf_counter() - train_start

# Inference benchmark at t = 1.0 (all 2001 spatial points at once)
xt_eval = np.column_stack([x_true, np.ones_like(x_true)])
xt_eval_tensor = torch.tensor(xt_eval, dtype=torch.float32, device=device)

model.eval()
with torch.no_grad():
    infer_start = time.perf_counter()
    u_pred_nn = model(xt_eval_tensor).cpu().numpy().flatten()
    infer_time_ms = (time.perf_counter() - infer_start) * 1000

# Grade against Answer Key at t = 1.0
u_true_final = U_true[-1]
rel_l2 = np.linalg.norm(u_pred_nn - u_true_final) / np.linalg.norm(u_true_final)

torch.save(model.state_dict(), "data/pure_nn.pt")

print("-" * 50)
print(f"Training Time:   {train_time_sec:.2f} s")
print(f"Inference Time:  {infer_time_ms:.3f} ms")
print(f"Relative L2 Err: {rel_l2:.6f}")