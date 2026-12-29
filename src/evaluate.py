import argparse
import csv
import glob
import os
import re
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from math_solver import run_fdm

os.makedirs("figures", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FILENAME_RE = re.compile(r"pinn_lbfgs_(l2|huber)_nu([0-9p]+)_seed(\d+)\.pt$")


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
            nn.Linear(64, 1),
        )

    def forward(self, xt):
        return self.net(xt)


def find_ckpt_for_nu(loss_type, nu, seed=None, fallback=None):
    """Find checkpoint matching exact nu (and optional seed), avoiding alphabetical glob bugs."""
    nu_tag = f"nu{nu:.5f}".replace(".", "p")
    if seed is not None:
        exact = f"data/pinn_lbfgs_{loss_type}_{nu_tag}_seed{seed}.pt"
        return exact if os.path.exists(exact) else fallback
    matches = sorted(glob.glob(f"data/pinn_lbfgs_{loss_type}_{nu_tag}_seed*.pt"))
    if matches:
        return matches[-1]
    return fallback


def load_model(path):
    if path is None or not os.path.exists(path):
        print(f"[skip] Checkpoint not found: {path}")
        return None
    m = MLP().to(device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    m.eval()
    print(f"[loaded] {path}")
    return m


def predict_grid(model, x_np, t_np):
    """Evaluate model on full (len(t), len(x)) grid."""
    X, T = np.meshgrid(x_np, t_np)
    xt = torch.tensor(
        np.column_stack([X.ravel(), T.ravel()]),
        dtype=torch.float32,
        device=device,
    )
    with torch.no_grad():
        u_pred = model(xt).cpu().numpy().reshape(len(t_np), len(x_np))
    return u_pred


def measure_shock(model, x_ref, u_ref_slice, t_val, nu):
    """Compute position error, relative width l/l*, and shape coefficient rho_s."""
    du_dx_ref = np.gradient(u_ref_slice, x_ref)
    idx_s = np.argmax(np.abs(du_dx_ref))
    x_s = x_ref[idx_s]

    left_mask = (x_ref >= x_s - 0.15) & (x_ref <= x_s - 0.02)
    right_mask = (x_ref >= x_s + 0.02) & (x_ref <= x_s + 0.15)
    u_L = np.mean(u_ref_slice[left_mask]) if np.any(left_mask) else np.max(u_ref_slice)
    u_R = np.mean(u_ref_slice[right_mask]) if np.any(right_mask) else np.min(u_ref_slice)
    delta = abs(u_L - u_R)
    l_star = 4.0 * nu / max(delta, 1e-12)

    x_t = torch.tensor(x_ref, dtype=torch.float32, device=device).view(-1, 1).requires_grad_(True)
    t_t = torch.full_like(x_t, float(t_val))
    u = model(torch.cat([x_t, t_t], dim=1))
    u_x = torch.autograd.grad(u, x_t, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x_t, torch.ones_like(u_x), create_graph=False)[0]

    u_np = u.detach().cpu().numpy().ravel()
    ux_np = u_x.detach().cpu().numpy().ravel()
    uxx_np = u_xx.detach().cpu().numpy().ravel()

    idx_theta = np.argmax(np.abs(ux_np))
    x_theta = x_ref[idx_theta]
    pos_err = abs(x_theta - x_s)

    max_slope = max(np.max(np.abs(ux_np)), 1e-12)
    l_pred = delta / (2.0 * max_slope)
    l_ratio = l_pred / l_star

    half_w = min(10.0 * l_pred, 0.5)
    win = np.abs(x_ref - x_theta) <= half_w
    if np.sum(win) > 5:
        u_w = u_np[win]
        ux_w = ux_np[win]
        uxx_w = uxx_np[win]
        s_val = 0.5 * (u_w[0] + u_w[-1])
        G_prime = (u_w - s_val) * ux_w
        A = np.trapezoid(G_prime ** 2, x_ref[win])
        B = np.trapezoid(G_prime * uxx_w, x_ref[win])
        C = np.trapezoid(uxx_w ** 2, x_ref[win])
        rho_s = B / np.sqrt(max(A * C, 1e-30))
    else:
        rho_s = np.nan

    return pos_err, l_ratio, rho_s


def exact_burgers_cole_hopf(x, t, nu, n_quad=256):
    if t == 0.0:
        return -np.sin(np.pi * x)
    y, w = np.polynomial.hermite.hermgauss(n_quad)
    eta = np.sqrt(4.0 * nu * t) * y
    z = x[:, None] - eta[None, :]
    log_weight = np.log(w)[None, :] - np.cos(np.pi * z) / (2.0 * np.pi * nu)
    log_weight -= np.max(log_weight, axis=1, keepdims=True)
    weights = np.exp(log_weight)
    num = -np.sum(np.sin(np.pi * z) * weights, axis=1)
    den = np.sum(weights, axis=1)
    return num / den


def run_aggregate(t_eval=(0.5, 0.7, 1.0)):
    ckpts = []
    for path in sorted(glob.glob("data/pinn_lbfgs_*_nu*_seed*.pt")):
        m = FILENAME_RE.search(os.path.basename(path))
        if not m:
            continue
        ckpts.append((float(m.group(2).replace("p", ".")), m.group(1), int(m.group(3)), path))

    if not ckpts:
        raise FileNotFoundError("No checkpoints matched data/pinn_lbfgs_*_nu*_seed*.pt")

    print(f"Found {len(ckpts)} checkpoints across {len(set(c[0] for c in ckpts))} viscosities.")

    x_ref = np.linspace(-1.0, 1.0, 20001)
    x_eval = torch.tensor(x_ref, dtype=torch.float32, device=device).view(-1, 1)
    gt_cache = {
        nu: {tv: exact_burgers_cole_hopf(x_ref, tv, nu=nu, n_quad=256) for tv in t_eval}
        for nu in sorted(set(c[0] for c in ckpts))
    }

    rows = []
    for nu, loss_type, seed, path in ckpts:
        model = MLP().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.eval()
        for tv in t_eval:
            u_ref = gt_cache[nu][tv]
            t_slice = torch.full_like(x_eval, float(tv))
            with torch.no_grad():
                u_pred = model(torch.cat([x_eval, t_slice], dim=1)).cpu().numpy().ravel()
            rel_l2 = float(np.linalg.norm(u_pred - u_ref) / np.linalg.norm(u_ref))
            l_inf = float(np.max(np.abs(u_pred - u_ref)))
            pos_err, l_ratio, rho_s = measure_shock(model, x_ref, u_ref, tv, nu)
            rows.append({
                "nu": f"{nu:.5f}",
                "loss_type": loss_type,
                "seed": seed,
                "t": f"{tv:.2f}",
                "rel_l2": rel_l2,
                "l_inf": l_inf,
                "pos_err": pos_err,
                "l_ratio": l_ratio,
                "rho_s": rho_s,
            })

    with open("data/all_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    groups = {}
    for r in rows:
        groups.setdefault((r["nu"], r["loss_type"], r["t"]), []).append(r)

    summary = []
    print("\n" + "=" * 102)
    print(f"{'nu':<9} {'loss':<6} {'t':<5} {'n':<3} | {'Rel L2':<18} {'L_inf':<18} {'Pos Err':<18} {'l/l*':<13} {'rho_s':<13}")
    print("=" * 102)
    for key in sorted(groups.keys(), key=lambda k: (-float(k[0]), k[1], float(k[2]))):
        nu_s, loss_type, tv = key
        grp = groups[key]

        def stat(metric, decimals=4):
            v = np.array([g[metric] for g in grp], dtype=float)
            s = float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
            return float(np.nanmean(v)), s, f"{np.nanmean(v):.{decimals}f} ± {s:.{decimals}f}"
        l2_m, l2_s, l2_str = stat("rel_l2", 4)
        li_m, li_s, li_str = stat("l_inf", 4)
        pe_m, pe_s, pe_str = stat("pos_err", 4)
        lr_m, lr_s, lr_str = stat("l_ratio", 3)
        rs_m, rs_s, rs_str = stat("rho_s", 4)
        print(f"{nu_s:<9} {loss_type:<6} {tv:<5} {len(grp):<3} | {l2_str:<18} {li_str:<18} {pe_str:<18} {lr_str:<13} {rs_str:<13}")
        summary.append({
            "nu": nu_s, "loss_type": loss_type, "t": tv, "n": len(grp),
            "rel_l2_mean": f"{l2_m:.6f}", "rel_l2_std": f"{l2_s:.6f}",
            "l_inf_mean": f"{li_m:.6f}", "l_inf_std": f"{li_s:.6f}",
            "pos_err_mean": f"{pe_m:.6f}", "pos_err_std": f"{pe_s:.6f}",
            "l_ratio_mean": f"{lr_m:.4f}", "l_ratio_std": f"{lr_s:.4f}",
            "rho_s_mean": f"{rs_m:.5f}", "rho_s_std": f"{rs_s:.5f}",
        })
    print("=" * 102)

    with open("data/summary_mean_std.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print("\nSaved data/all_runs.csv and data/summary_mean_std.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None, help="Evaluate a specific seed")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate all saved PINN checkpoints into CSVs")
    args = parser.parse_args()

    if args.aggregate:
        run_aggregate()
        raise SystemExit(0)

    gt = np.load("data/ground_truth.npz")
    x_true = gt["x"]
    t_true = gt["t"]
    u_true_all = gt["u"]
    u_true = u_true_all[-1]
    nu = float(gt["nu"]) if "nu" in gt else (0.01 / np.pi)

    nu_tag = f"nu{nu:.5f}".replace(".", "p")
    seed_tag = f"seed{args.seed}" if args.seed is not None else "latest"
    run_tag = f"{nu_tag}_{seed_tag}"
    title_meta = f"ν = {nu:.5f}, {f'seed = {args.seed}' if args.seed is not None else 'latest seed'}"

    models = {
        "Pure NN": load_model("data/pure_nn.pt"),
        "PINN (L2)": load_model(find_ckpt_for_nu("l2", nu, seed=args.seed, fallback="data/pinn_lbfgs.pt")),
        "PINN (Huber)": load_model(find_ckpt_for_nu("huber", nu, seed=args.seed)),
    }
    models = {k: v for k, v in models.items() if v is not None}

    preds_all = {name: predict_grid(m, x_true, t_true) for name, m in models.items()}

    print("\n" + "=" * 86)
    print(f"{'Model':<15} {'t':>4} | {'Rel L2':>9} {'L_inf':>9} | {'Pos Err':>9} {'l / l*':>8} {'rho_s':>8}")
    print("=" * 86)
    for t_val in [0.5, 0.7, 1.0]:
        t_idx = int(np.argmin(np.abs(t_true - t_val)))
        u_ref = u_true_all[t_idx]
        for name, m in models.items():
            u_p = preds_all[name][t_idx]
            rel_l2 = np.linalg.norm(u_p - u_ref) / np.linalg.norm(u_ref)
            l_inf = np.max(np.abs(u_p - u_ref))
            pos_err, l_ratio, rho_s = measure_shock(m, x_true, u_ref, t_true[t_idx], nu)
            print(
                f"{name:<15} {t_true[t_idx]:>4.2f} | {rel_l2:>9.6f} {l_inf:>9.6f} | "
                f"{pos_err:>9.6f} {l_ratio:>8.3f} {rho_s:>8.4f}"
            )
        print("-" * 86)

    x_fdm51, u_fdm51, _ = run_fdm(51, nu=nu)
    palette = {
        "Pure NN": ("tab:blue", ":"),
        "PINN (L2)": ("tab:green", "-."),
        "PINN (Huber)": ("tab:red", "--"),
    }

    shock_path = f"figures/shockwave_comparison_{run_tag}.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(x_true, u_true, "k-", linewidth=2.2, label="Cole-Hopf Exact")
    ax1.plot(x_fdm51, u_fdm51, "--", color="tab:orange", linewidth=1.4, label="FDM (nx=51)")
    for name in models:
        c, ls = palette.get(name, ("tab:purple", "-"))
        ax1.plot(x_true, preds_all[name][-1], ls, color=c, linewidth=1.9, label=name)
    ax1.set_title(f"1D Burgers' Solution at t = 1.0 ({title_meta})")
    ax1.set_xlabel("Position x")
    ax1.set_ylabel("Velocity u(x, 1.0)")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(x_true, u_true, "k-", linewidth=2.2, label="Cole-Hopf Exact")
    ax2.plot(x_fdm51, u_fdm51, "o--", color="tab:orange", markersize=3.5, linewidth=1.3, label="FDM (nx=51)")
    for name in models:
        c, ls = palette.get(name, ("tab:purple", "-"))
        ax2.plot(x_true, preds_all[name][-1], ls, color=c, linewidth=1.9, label=name)
    ax2.set_xlim(-0.15, 0.15)
    ax2.set_title(f"Zoom: Shockwave Steepness ({title_meta})")
    ax2.set_xlabel("Position x")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(shock_path, dpi=200)
    plt.close()

    heat_path = f"figures/error_heatmaps_{run_tag}.png"
    n_models = len(models)
    if n_models > 0:
        err_maps = {name: np.abs(preds_all[name] - u_true_all) for name in models}
        vmax = max(np.max(e) for e in err_maps.values())

        fig, axes = plt.subplots(
            1, n_models,
            figsize=(5.2 * n_models, 4.3),
            sharey=True,
            layout="constrained",
        )
        if n_models == 1:
            axes = [axes]
        for ax, (name, err) in zip(axes, err_maps.items()):
            im = ax.pcolormesh(x_true, t_true, err, shading="auto", cmap="inferno", vmin=0.0, vmax=vmax)
            ax.set_title(f"{name}\nmax |err| = {np.max(err):.4f}")
            ax.set_xlabel("Position x")
            if ax is axes[0]:
                ax.set_ylabel("Time t")
        fig.colorbar(im, ax=axes, label="Absolute Error |u_pred - u_true|", shrink=0.9)
        fig.suptitle(f"Spatiotemporal Error Heatmaps ({title_meta})")
        plt.savefig(heat_path, dpi=200, bbox_inches="tight")
        plt.close()

    snap_path = f"figures/time_snapshots_{run_tag}.png"
    snap_times = [0.25, 0.50, 0.75, 1.00]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, tv in zip(axes.ravel(), snap_times):
        idx = int(np.argmin(np.abs(t_true - tv)))
        ax.plot(x_true, u_true_all[idx], "k-", linewidth=2.0, label="Cole-Hopf Exact")
        for name in models:
            c, ls = palette.get(name, ("tab:purple", "-"))
            ax.plot(x_true, preds_all[name][idx], ls, color=c, linewidth=1.7, label=name)
        ax.set_title(f"t = {t_true[idx]:.2f}")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[1, :]:
        ax.set_xlabel("Position x")
    for ax in axes[:, 0]:
        ax.set_ylabel("Velocity u(x, t)")
    fig.suptitle(f"Shock Evolution Over Time ({title_meta})", y=1.01)
    plt.tight_layout()
    plt.savefig(snap_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"\nSaved {shock_path}, {heat_path}, and {snap_path}")