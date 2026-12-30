import time
import numpy as np


def run_fdm(nx, t_max=1.0, nu=0.01 / np.pi):
    x = np.linspace(-1.0, 1.0, nx)
    dx = x[1] - x[0]

    dt_conv = dx / 1.0
    dt_diff = 0.5 * (dx ** 2) / nu
    dt = min(dt_conv, dt_diff) * 0.4
    nt = int(round(t_max / dt))
    dt = t_max / nt

    u = -np.sin(np.pi * x)
    u[0] = 0.0
    u[-1] = 0.0

    start_time = time.perf_counter()

    for _ in range(nt):
        u_next = np.zeros_like(u)
        uL = u[:-1]
        uR = u[1:]
        fL = 0.5 * (uL ** 2)
        fR = 0.5 * (uR ** 2)
        shock_flux = np.where(0.5 * (uL + uR) >= 0.0, fL, fR)
        rare_flux = np.where((uL <= 0.0) & (0.0 <= uR), 0.0, np.minimum(fL, fR))
        F = np.where(uL >= uR, shock_flux, rare_flux)

        dF_dx = (F[1:] - F[:-1]) / dx
        d2u_dx2 = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dx ** 2)
        u_next[1:-1] = u[1:-1] + dt * (nu * d2u_dx2 - dF_dx)
        u_next[0] = 0.0
        u_next[-1] = 0.0
        u = u_next

    runtime_sec = time.perf_counter() - start_time
    return x, u, runtime_sec


def run_fdm_nonconservative(nx, t_max=1.0, nu=0.01 / np.pi):
    """Explicit non-conservative upwind FDM for u_t + u * u_x = nu * u_xx."""
    x = np.linspace(-1.0, 1.0, nx)
    dx = x[1] - x[0]

    dt_conv = dx / 1.0
    dt_diff = 0.5 * (dx ** 2) / nu
    dt = min(dt_conv, dt_diff) * 0.4
    nt = int(round(t_max / dt))
    dt = t_max / nt

    u = -np.sin(np.pi * x)
    u[0] = 0.0
    u[-1] = 0.0

    start_time = time.perf_counter()

    for _ in range(nt):
        u_prev = u.copy()
        du_dx = np.where(
            u_prev >= 0.0,
            (u_prev - np.roll(u_prev, 1)) / dx,
            (np.roll(u_prev, -1) - u_prev) / dx,
        )
        d2u_dx2 = np.zeros_like(u_prev)
        d2u_dx2[1:-1] = (u_prev[2:] - 2.0 * u_prev[1:-1] + u_prev[:-2]) / (dx ** 2)

        u = u_prev - dt * u_prev * du_dx + dt * nu * d2u_dx2
        u[0] = 0.0
        u[-1] = 0.0

    runtime_sec = time.perf_counter() - start_time
    return x, u, runtime_sec

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--nu", type=float, default=0.01 / np.pi)
    parser.add_argument("--scheme", choices=["godunov", "nonconservative"], default="nonconservative")
    args = parser.parse_args()

    gt = np.load("data/ground_truth.npz")
    x_true = gt["x"]
    u_true_final = gt["u"][-1]

    solver = run_fdm if args.scheme == "godunov" else run_fdm_nonconservative
    print(f"Scheme: {args.scheme}")
    print(f"{'Grid (nx)':<12} | {'Runtime (ms)':<15} | {'Rel L2 (on ref grid)':<20}")
    print("-" * 58)

    for nx in [51, 101, 251, 501]:
        x_pred, u_pred, runtime = solver(nx, 1.0, args.nu)
        u_pred_interp = np.interp(x_true, x_pred, u_pred)
        rel_l2 = np.linalg.norm(u_pred_interp - u_true_final) / np.linalg.norm(u_true_final)
        print(f"{nx:<12} | {runtime * 1000:<15.3f} | {rel_l2:<20.6f}")