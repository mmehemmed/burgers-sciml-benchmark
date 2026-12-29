import time
import numpy as np
import torch
import torch.nn as nn

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

gt = np.load("data/ground_truth.npz")
U_true = gt["u"]
x_true = gt["x"]
t_true = gt["t"]

N_train = 10000
t_idx = np.random.randint(0, len(t_true), size=N_train)
x_idx = np.random.randint(0, len(x_true), size=N_train)

XT_train = np.column_stack([x_true[x_idx], t_true[t_idx]])
U_train = U_true[t_idx, x_idx].reshape(-1, 1)

xt_tensor = torch.tensor(XT_train, dtype=torch.float32, device=device)
u_tensor = torch.tensor(U_train, dtype=torch.float32, device=device)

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


loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

epochs = 5000
train_start = time.perf_counter()

for epoch in range(1, epochs + 1):
    optimizer.zero_grad()
    preds = model(xt_tensor)
    loss = loss_fn(preds, u_tensor)
    loss.backward()
    optimizer.step()

    if epoch % 1000 == 0:
        print(f"Epoch {epoch}/{epochs} | MSE Loss: {loss.item():.6f}")

train_time_sec = time.perf_counter() - train_start

xt_eval = np.column_stack([x_true, np.ones_like(x_true)])
xt_eval_tensor = torch.tensor(xt_eval, dtype=torch.float32, device=device)

model.eval()
with torch.no_grad():
    infer_start = time.perf_counter()
    u_pred_nn = model(xt_eval_tensor).cpu().numpy().flatten()
    infer_time_ms = (time.perf_counter() - infer_start) * 1000

u_true_final = U_true[-1]
rel_l2 = np.linalg.norm(u_pred_nn - u_true_final) / np.linalg.norm(u_true_final)

torch.save(model.state_dict(), "data/pure_nn.pt")

print("-" * 50)
print(f"Training Time:   {train_time_sec:.2f} s")
print(f"Inference Time:  {infer_time_ms:.3f} ms")
print(f"Relative L2 Err: {rel_l2:.6f}")