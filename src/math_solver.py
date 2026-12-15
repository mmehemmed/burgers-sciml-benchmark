import time
import numpy as np

def run_fdm(nx, t_max=1.0, nu=0.01 / np.pi):
    # Setup grid and safe time step (same as ground_truth.py)
    x = np.linspace(-1.0, 1.0, nx)
    dx = x[1] - x[0]

    dt_conv = dx / 1.0
    dt_diff = 0.5 * (dx ** 2) / nu
    dt = min(dt_conv, dt_diff) * 0.4
    nt = int(round(t_max / dt))
    dt = t_max / nt

    # Initial wave
    u = -np.sin(np.pi * x)
    u[0] = 0.0
    u[-1] = 0.0

    # Start high-precision stopwatch right before the math loop
    start_time = time.perf_counter()

    for _ in range(nt):
        u_next = np.zeros_like(u)
        du_dx = np.where(
            u[1:-1] >= 0,
            (u[1:-1] - u[:-2]) / dx,
            (u[2:] - u[1:-1]) / dx
        )
        d2u_dx2 = (u[2:] - 2 * u[1:-1] + u[:-2]) / (dx ** 2)
        u_next[1:-1] = u[1:-1] + dt * (nu * d2u_dx2 - u[1:-1] * du_dx)
    
        u_next[0] = 0.0
        u_next[-1] = 0.0
        u = u_next

    # Stop stopwatch (we only need the final wave u at t=1.0)
    runtime_sec = time.perf_counter() - start_time

    return x, u, runtime_sec

if __name__ == "__main__":
    # Load Answer Key
    gt = np.load("data/ground_truth.npz")
    x_true = gt["x"]
    u_true_final = gt["u"][-1]  # Final wave snapshot at t = 1.0

    print(f"{'Grid (nx)':<12} | {'Runtime (ms)':<15} | {'Relative L2 Error':<18}")
    print("-" * 50)

    for nx in [51, 101, 251, 501]:
        x_pred, u_pred, runtime = run_fdm(nx)
        
        # Match Answer Key points to the coarse grid positions
        u_ref = np.interp(x_pred, x_true, u_true_final)
        
        # Calculate Relative L2 Error
        rel_l2 = np.linalg.norm(u_pred - u_ref) / np.linalg.norm(u_ref)
        
        print(f"{nx:<12} | {runtime * 1000:<15.3f} | {rel_l2:<18.6f}")