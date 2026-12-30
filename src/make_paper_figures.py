import os
import re
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ground_truth import exact_burgers_cole_hopf
from math_solver import run_fdm

os.makedirs("figures", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, xt):
        return self.net(xt)


import json
import math
import re


def _parse_sweep_results(path="data/sweep_results.txt"):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    block_re = re.compile(
        r"=== nu=([0-9.]+) \| loss=(l2|huber) \| seed=(\d+) ===(.*?)(?=\n=== |\Z)",
        re.S,
    )
    row_re = re.compile(
        r"^\s*PINN \((L2|Huber)\)\s+([0-9.]+)\s*\|\s*([0-9.]+)\s+([0-9.]+)\s*\|\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$",
        re.M,
    )

    records = []
    for m in block_re.finditer(text):
        nu = float(m.group(1))
        loss = m.group(2)
        seed = int(m.group(3))
        body = m.group(4)

        total_time_m = re.search(r"Total Training Time \(Adam \+ L-BFGS\):\s*([0-9.]+)\s*s", body)
        infer_time_m = re.search(r"Inference Time:\s*([0-9.]+)\s*ms", body)
        total_time = float(total_time_m.group(1)) if total_time_m else float("nan")
        infer_time = float(infer_time_m.group(1)) if infer_time_m else float("nan")

        for r in row_re.finditer(body):
            t_val = float(r.group(2))
            records.append({
                "nu": nu,
                "loss": loss,
                "seed": seed,
                "t": t_val,
                "rel_l2": float(r.group(3)),
                "l_inf": float(r.group(4)),
                "pos_err": float(r.group(5)),
                "width_ratio": float(r.group(6)),
                "rho_s": float(r.group(7)),
                "train_time_s": total_time,
                "infer_time_ms": infer_time,
            })

    if not records:
        raise RuntimeError(f"No PINN evaluation rows parsed from {path}")
    return records


def _mann_whitney_two_sided_exact(a, b):
    """Exact two-sided Mann-Whitney U p-value for small equal/unequal samples (no SciPy required)."""
    a = list(a)
    b = list(b)
    n_a, n_b = len(a), len(b)
    combined = [(val, 0) for val in a] + [(val, 1) for val in b]
    combined.sort(key=lambda x: x[0])

    # Average ranks for ties
    ranks = [0.0] * len(combined)
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j

    r_a = sum(ranks[idx] for idx, (_, grp) in enumerate(combined) if grp == 0)
    u_a = r_a - n_a * (n_a + 1) / 2.0
    u_b = n_a * n_b - u_a
    u_obs = min(u_a, u_b)

    # Exact enumeration when C(n_a+n_b, n_a) <= 200_000
    from itertools import combinations
    total_n = n_a + n_b
    n_comb = math.comb(total_n, n_a)
    if n_comb <= 200_000:
        ge = 0
        for idx_a in combinations(range(total_n), n_a):
            set_a = set(idx_a)
            ra = sum(ranks[k] for k in range(total_n) if k in set_a)
            ua = ra - n_a * (n_a + 1) / 2.0
            ub = n_a * n_b - ua
            if min(ua, ub) <= u_obs + 1e-12:
                ge += 1
        return float(ge / n_comb)

    # Normal approximation fallback
    mu = n_a * n_b / 2.0
    sigma = math.sqrt(n_a * n_b * (total_n + 1) / 12.0)
    z = (u_obs - mu) / sigma
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xm, ym = x - x.mean(), y - y.mean()
    denom = math.sqrt(float((xm * xm).sum() * (ym * ym).sum()))
    return float((xm * ym).sum() / denom) if denom > 0 else float("nan")


def _rankdata(a):
    order = np.argsort(a)
    ranks = np.empty_like(order, dtype=float)
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j < n and a[order[j]] == a[order[i]]:
            j += 1
        avg = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg
        i = j
    return ranks


def make_sweep_summary(sweep_path="data/sweep_results.txt", out_json="data/sweep_summary.json"):
    records = _parse_sweep_results(sweep_path)
    nus = sorted({r["nu"] for r in records}, reverse=True)
    times = sorted({r["t"] for r in records})
    metrics = ["rel_l2", "l_inf", "pos_err", "width_ratio", "rho_s"]

    summary = {"groups": {}, "tests": {}, "correlations": {}}

    for nu in nus:
        nu_key = f"{nu:.6f}"
        for t_val in times:
            for loss in ("l2", "huber"):
                sub = [r for r in records if r["nu"] == nu and r["t"] == t_val and r["loss"] == loss]
                key = f"{nu_key}|t={t_val:.2f}|{loss}"
                group_entry = {"n": len(sub)}
                for m in metrics:
                    vals = [r[m] for r in sub]
                    group_entry[m] = {
                        "mean": float(np.mean(vals)),
                        "sd": float(np.std(vals, ddof=1)),
                        "median": float(np.median(vals)),
                    }
                summary["groups"][key] = group_entry
            for m in metrics:
                a = [r[m] for r in records if r["nu"] == nu and r["t"] == t_val and r["loss"] == "l2"]
                b = [r[m] for r in records if r["nu"] == nu and r["t"] == t_val and r["loss"] == "huber"]
                tkey = f"{nu_key}|t={t_val:.2f}|{m}"
                summary["tests"][tkey] = _mann_whitney_two_sided_exact(a, b)

    # Low-viscosity drift scaling (nu <= 1e-3)
    low_t1 = [r for r in records if r["nu"] <= 1.5e-3 and abs(r["t"] - 1.0) < 1e-9]
    pos_t1 = np.array([r["pos_err"] for r in low_t1])
    l2_t1 = np.array([r["rel_l2"] for r in low_t1])
    summary["correlations"]["low_nu_t1_n"] = len(low_t1)
    summary["correlations"]["low_nu_t1_sqrt_pos_pearson"] = _pearson(np.sqrt(pos_t1), l2_t1)
    summary["correlations"]["low_nu_t1_pos_pearson"] = _pearson(pos_t1, l2_t1)
    summary["correlations"]["low_nu_t1_pos_spearman"] = _pearson(_rankdata(pos_t1), _rankdata(l2_t1))

    low_all = [r for r in records if r["nu"] <= 1.5e-3]
    pos_all = np.array([r["pos_err"] for r in low_all])
    l2_all = np.array([r["rel_l2"] for r in low_all])
    summary["correlations"]["low_nu_all_n"] = len(low_all)
    summary["correlations"]["low_nu_all_sqrt_pos_pearson"] = _pearson(np.sqrt(pos_all), l2_all)
    summary["correlations"]["low_nu_all_pos_pearson"] = _pearson(pos_all, l2_all)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 4-panel summary figure (kept consistent with its caption: medians + IQR or SD bars)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), layout="constrained")

    # (A) Terminal Rel L2 at t=1.0 (box/scatter per regime & loss)
    ax = axes[0, 0]
    labels, box_data, colors = [], [], []
    for nu in nus:
        for loss, col in (("l2", "tab:green"), ("huber", "tab:red")):
            vals = [r["rel_l2"] for r in records if r["nu"] == nu and abs(r["t"] - 1.0) < 1e-9 and r["loss"] == loss]
            labels.append(f"{nu:.4g}\n{loss.upper()}")
            box_data.append(vals)
            colors.append(col)
    bp = ax.boxplot(box_data, tick_labels=labels, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
    for idx, (vals, col) in enumerate(zip(box_data, colors), start=1):
        ax.scatter([idx] * len(vals), vals, color=col, s=22, zorder=3)
    ax.set_yscale("log")
    ax.set_title(r"(A) Terminal Rel. $L^2$ at $t = 1.0$ (box + seeds)")
    ax.set_ylabel(r"Relative $L^2$ Error")
    ax.grid(True, which="both", alpha=0.25)

    # (B) Terminal shock position error at t=1.0 (mean ± SD)
    ax = axes[0, 1]
    x_pos = np.arange(len(nus))
    w = 0.35
    for offset, loss, col in ((-w / 2, "l2", "tab:green"), (w / 2, "huber", "tab:red")):
        means = [
            np.mean([r["pos_err"] for r in records if r["nu"] == nu and abs(r["t"] - 1.0) < 1e-9 and r["loss"] == loss])
            for nu in nus
        ]
        sds = [
            np.std([r["pos_err"] for r in records if r["nu"] == nu and abs(r["t"] - 1.0) < 1e-9 and r["loss"] == loss], ddof=1)
            for nu in nus
        ]
        ax.bar(x_pos + offset, means, width=w, yerr=sds, capsize=3, color=col, alpha=0.75, label=f"PINN ({loss.upper()})")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r"$0.01/\pi$", r"$10^{-3}$", r"$5 \times 10^{-4}$"])
    ax.set_title(r"(B) Terminal Drift $|x_\theta - x_s|$ (mean $\pm$ SD)")
    ax.set_ylabel(r"Position Error $|x_\theta - x_s|$")
    ax.legend(frameon=True)
    ax.grid(True, axis="y", alpha=0.25)

    # (C) Temporal rho_s for nu <= 1e-3 (mean ± SD)
    ax = axes[1, 0]
    for nu in (1e-3, 5e-4):
        for loss, marker, ls in (("l2", "o", "--"), ("huber", "s", "-")):
            means = [
                np.mean([r["rho_s"] for r in records if abs(r["nu"] - nu) < 1e-9 and abs(r["t"] - tv) < 1e-9 and r["loss"] == loss])
                for tv in times
            ]
            sds = [
                np.std([r["rho_s"] for r in records if abs(r["nu"] - nu) < 1e-9 and abs(r["t"] - tv) < 1e-9 and r["loss"] == loss], ddof=1)
                for tv in times
            ]
            lbl = rf"$\nu={nu:.0e}$ {loss.upper()}"
            ax.errorbar(times, means, yerr=sds, marker=marker, ls=ls, capsize=3, label=lbl)
    ax.set_title(r"(C) Shape Coefficient $\rho_s$ Over Time (mean $\pm$ SD)")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"$\rho_s$")
    ax.set_ylim(0.0, 1.08)
    ax.legend(ncol=2, fontsize=8, frameon=True)
    ax.grid(True, alpha=0.25)

    ax = axes[1, 1]
    for loss, col, marker in (("l2", "tab:green", "o"), ("huber", "tab:red", "s")):
        sub = [r for r in low_t1 if r["loss"] == loss]
        ax.scatter([r["pos_err"] for r in sub], [r["rel_l2"] for r in sub], color=col, marker=marker, s=36, label=f"PINN ({loss.upper()})")
    grid_x = np.linspace(0.0, max(pos_t1) * 1.05, 200)
    sqrt_x = np.sqrt(pos_t1)
    scale = float(np.dot(sqrt_x, l2_t1) / np.dot(sqrt_x, sqrt_x))
    r_val = summary["correlations"]["low_nu_t1_sqrt_pos_pearson"]
    ax.plot(grid_x, scale * np.sqrt(grid_x), "k--", lw=1.6, label=rf"$\propto \sqrt{{|x_\theta - x_s|}}$ ($r={r_val:.4f}$)")
    ax.set_title(r"(D) Low-$\nu$ Drift Scaling ($n=20$, $t=1.0$)")
    ax.set_xlabel(r"Position Error $|x_\theta - x_s|$")
    ax.set_ylabel(r"Relative $L^2$ Error")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)

    out_png = "figures/sweep_benchmark_summary.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"[saved] {out_png} and {out_json}")

def load_pinn(loss_type, nu, seed):
    nu_tag = f"nu{nu:.5f}".replace(".", "p")
    path = f"data/pinn_lbfgs_{loss_type}_{nu_tag}_seed{seed}.pt"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    m = MLP().to(device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    m.eval()
    return m


def run_godunov_fdm(nx, nu, t_final=1.0):
    """Conservative Godunov upwind flux check for u_t + (0.5*u^2)_x = nu * u_xx."""
    x = np.linspace(-1.0, 1.0, nx)
    dx = x[1] - x[0]
    dt = 0.4 * min(dx, 0.5 * dx * dx / nu)
    nt = int(np.ceil(t_final / dt))
    dt = t_final / nt
    u = -np.sin(np.pi * x)
    u[0] = 0.0
    u[-1] = 0.0

    for _ in range(nt):
        u_L = u[:-1]
        u_R = u[1:]
        f_L = 0.5 * u_L * u_L
        f_R = 0.5 * u_R * u_R
        flux = np.where(
            u_L >= u_R,
            np.maximum(f_L, f_R),
            np.where((u_L < 0.0) & (0.0 < u_R), 0.0, np.minimum(f_L, f_R)),
        )
        u_next = u.copy()
        adv = (flux[1:] - flux[:-1]) / dx
        diff = nu * (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dx * dx)
        u_next[1:-1] = u[1:-1] - dt * adv + dt * diff
        u_next[0] = 0.0
        u_next[-1] = 0.0
        u = u_next
    return x, u


def predict_slice(model, x_np, t_val):
    xt = torch.tensor(
        np.column_stack([x_np, np.full_like(x_np, float(t_val))]),
        dtype=torch.float32,
        device=device,
    )
    with torch.no_grad():
        return model(xt).cpu().numpy().ravel()


def predict_grid(model, x_np, t_np):
    X, T = np.meshgrid(x_np, t_np)
    xt = torch.tensor(
        np.column_stack([X.ravel(), T.ravel()]),
        dtype=torch.float32,
        device=device,
    )
    with torch.no_grad():
        return model(xt).cpu().numpy().reshape(len(t_np), len(x_np))

def run_nonconservative_upwind_fdm(nx, nu, t_final=1.0):
    """Explicit non-conservative upwind FDM: u_t + u * u_x = nu * u_xx."""
    x = np.linspace(-1.0, 1.0, nx)
    dx = x[1] - x[0]
    dt = 0.4 * min(dx, 0.5 * dx * dx / nu)
    nt = int(np.ceil(t_final / dt))
    dt = t_final / nt

    u = -np.sin(np.pi * x)
    u[0] = 0.0
    u[-1] = 0.0

    for _ in range(nt):
        u_prev = u.copy()
        # Upwind advection for u * du/dx
        du_dx = np.where(
            u_prev >= 0.0,
            (u_prev - np.roll(u_prev, 1)) / dx,
            (np.roll(u_prev, -1) - u_prev) / dx,
        )
        d2u_dx2 = np.zeros_like(u_prev)
        d2u_dx2[1:-1] = (u_prev[2:] - 2.0 * u_prev[1:-1] + u_prev[:-2]) / (dx * dx)

        u = u_prev - dt * u_prev * du_dx + dt * nu * d2u_dx2
        u[0] = 0.0
        u[-1] = 0.0

    return x, u


def make_fig_fdm():
    nus = [
        (0.01 / np.pi, r"$\nu = 0.01/\pi$"),
        (1e-3, r"$\nu = 10^{-3}$"),
        (5e-4, r"$\nu = 5 \times 10^{-4}$"),
    ]
    grids = [51, 101, 251, 501]
    x_fine = np.linspace(-1.0, 1.0, 20001)

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), sharey=True)
    for ax, (nu, label) in zip(axes, nus):
        u_ref_fine = exact_burgers_cole_hopf(x_fine, 1.0, nu=nu, n_quad=256)
        err_node, err_dense, err_god = [], [], []

        ax.set_xscale("log")
        ax.set_xlim(45, 580)
        ax.xaxis.set_major_locator(FixedLocator(grids))
        ax.xaxis.set_major_formatter(FixedFormatter([str(g) for g in grids]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="major", labelsize=9)
        ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
        ax.grid(True, which="major", alpha=0.35)

        for nx in grids:
            x_nc, u_nc = run_nonconservative_upwind_fdm(nx, nu=nu)
            u_ref_node = exact_burgers_cole_hopf(x_nc, 1.0, nu=nu, n_quad=256)

            e_node = np.linalg.norm(u_nc - u_ref_node) / np.linalg.norm(u_ref_node)
            e_dense = np.linalg.norm(np.interp(x_fine, x_nc, u_nc) - u_ref_fine) / np.linalg.norm(u_ref_fine)

            x_god, u_god = run_godunov_fdm(nx, nu=nu)
            e_god = np.linalg.norm(np.interp(x_fine, x_god, u_god) - u_ref_fine) / np.linalg.norm(u_ref_fine)

            err_node.append(e_node)
            err_dense.append(e_dense)
            err_god.append(e_god)

            if abs(nu - 0.01 / np.pi) < 1e-12 and nx == 501:
                print(f"[check nu=0.01/pi, nx=501] non-cons dense={e_dense:.4f}, godunov dense={e_god:.4f}")

        ax.loglog(grids, err_node, "o--", color="tab:orange", lw=1.6, ms=5.5,
                  label="Non-cons. FDM (own mesh nodes)")
        ax.loglog(grids, err_dense, "s-", color="tab:blue", lw=1.8, ms=5.5,
                  label="Non-cons. FDM ($n_x=20{,}001$ grid)")
        ax.loglog(grids, err_god, "^-", color="tab:green", lw=1.8, ms=5.5,
                  label="Conservative Godunov ($n_x=20{,}001$)")
        ax.set_title(label)
        ax.set_xlabel("Spatial Grid Points $n_x$")
        ax.set_xticks(grids)
        ax.set_xticklabels([str(g) for g in grids])
        ax.grid(True, which="both", alpha=0.28)

    axes[0].set_ylabel(r"Relative $L^2$ Error at $t = 1.0$")
    axes[0].legend(loc="lower left", frameon=True)
    fig.tight_layout()
    out = "figures/fdm_aliasing_convergence.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[saved] {out}")


def make_fig_profiles():
    x_fine = np.linspace(-1.0, 1.0, 20001)

    panels = [
        (1e-3, 0.50, 1, 1, r"(A) $\nu = 10^{-3},\ t = 0.50$ (seed 1)"),
        (1e-3, 1.00, 0, 0, r"(B) $\nu = 10^{-3},\ t = 1.00$ (seed 0)"),
        (5e-4, 0.50, 2, 0, r"(C) $\nu = 5 \times 10^{-4},\ t = 0.50$ ($L^2$ s2, Huber s0)"),
        (5e-4, 1.00, 4, 3, r"(D) $\nu = 5 \times 10^{-4},\ t = 1.00$ ($L^2$ s4, Huber s3)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.4), sharey=True)
    for ax, (nu, tv, s_l2, s_hub, title) in zip(axes.ravel(), panels):
        u_ref = exact_burgers_cole_hopf(x_fine, tv, nu=nu, n_quad=256)
        m_l2 = load_pinn("l2", nu, s_l2)
        m_hub = load_pinn("huber", nu, s_hub)
        u_l2 = predict_slice(m_l2, x_fine, tv)
        u_hub = predict_slice(m_hub, x_fine, tv)

        ax.plot(x_fine, u_ref, "k-", lw=2.2, label="Cole-Hopf Exact")
        if tv == 1.00:
            x_fdm, u_fdm, _ = run_fdm(501, nu=nu)
            ax.plot(x_fdm, u_fdm, ":", color="tab:orange", lw=1.9, label="FDM ($n_x=501$)")
        ax.plot(x_fine, u_l2, "-.", color="tab:green", lw=1.9, label=f"PINN ($L^2$, seed {s_l2})")
        ax.plot(x_fine, u_hub, "--", color="tab:red", lw=1.9, label=f"PINN (Huber, seed {s_hub})")

        ax.axvline(0.0, color="gray", lw=0.8, ls=":")
        ax.set_xlim(-0.25, 0.25)
        ax.set_ylim(-1.15, 1.15)
        ax.set_title(title)
        ax.grid(alpha=0.28)
        ax.legend(loc="upper right", frameon=True)

    axes[1, 0].set_xlabel("Position $x$ (zoomed around $x_s = 0$)")
    axes[1, 1].set_xlabel("Position $x$ (zoomed around $x_s = 0$)")
    axes[0, 0].set_ylabel("Velocity $u(x, t)$")
    axes[1, 0].set_ylabel("Velocity $u(x, t)$")
    fig.tight_layout()
    out = "figures/smearing_vs_drift_profiles.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[saved] {out}")


def make_fig_heatmaps():
    x_grid = np.linspace(-1.0, 1.0, 1001)
    t_grid = np.linspace(0.0, 1.0, 101)

    cases = [
        (1e-3, 1, r"$\nu = 10^{-3}$ (seed 1)"),
        (5e-4, 0, r"$\nu = 5 \times 10^{-4}$ (seed 0)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), sharex=True, sharey=True, layout="constrained")
    t_shock = 1.0 / np.pi

    for row_idx, (nu, seed, row_label) in enumerate(cases):
        U_ref = np.array([exact_burgers_cole_hopf(x_grid, tv, nu=nu, n_quad=256) for tv in t_grid])
        m_l2 = load_pinn("l2", nu, seed)
        m_hub = load_pinn("huber", nu, seed)
        err_l2 = np.abs(predict_grid(m_l2, x_grid, t_grid) - U_ref)
        err_hub = np.abs(predict_grid(m_hub, x_grid, t_grid) - U_ref)
        vmax = max(float(np.max(err_l2)), float(np.max(err_hub)))

        for col_idx, (name, err) in enumerate([(r"PINN ($L^2$)", err_l2), ("PINN (Huber)", err_hub)]):
            ax = axes[row_idx, col_idx]
            im = ax.pcolormesh(x_grid, t_grid, err, shading="auto", cmap="inferno", vmin=0.0, vmax=vmax)
            ax.axhline(t_shock, color="cyan", ls="--", lw=1.0, alpha=0.85)
            ax.set_title(f"{name} — {row_label} (max $|e| = {np.max(err):.3f}$)")
            if row_idx == 1:
                ax.set_xlabel("Position $x$")
            if col_idx == 0:
                ax.set_ylabel("Time $t$")
        fig.colorbar(im, ax=axes[row_idx, :], label=r"$|u_\theta(x, t) - u(x, t)|$", shrink=0.92)

    out = "figures/spatiotemporal_error_heatmaps.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[saved] {out}")




def make_fig_ic_trajectories():
    with open("data/sweep_results.txt", "r") as f:
        text = f.read()

    block_re = re.compile(r"=== nu=([0-9.]+) \| loss=(l2|huber) \| seed=(\d+) ===(.*?)(?=\n=== |\Z)", re.S)
    adam_re = re.compile(r"Epoch (\d+)/5000 \| Total: [0-9.]+ \(IC: ([0-9.]+),")
    lbfgs_re = re.compile(r"L-BFGS Iter (\d+) \| Total: [0-9.]+ \(IC: ([0-9.]+),")

    x_grid = [1000, 2000, 3000, 4000, 5000, 5500, 6000, 6500, 7000, 7500, 8000, 8500, 9000, 9500, 10000, 10500]
    data = {}

    for m in block_re.finditer(text):
        nu_s, loss, seed, body = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        pts = {}
        for ep, ic in adam_re.findall(body):
            pts[int(ep)] = max(float(ic), 5e-7)
        for it, ic in lbfgs_re.findall(body):
            pts[5000 + int(it)] = max(float(ic), 5e-7)


        series = []
        last_val = np.nan
        for xv in x_grid:
            if xv in pts:
                last_val = pts[xv]
            series.append(last_val)
        data.setdefault((nu_s, loss), []).append(series)

    panels = [
        ("0.003183", r"(A) $\nu = 0.01/\pi$"),
        ("0.001000", r"(B) $\nu = 10^{-3}$"),
        ("0.000500", r"(C) $\nu = 5 \times 10^{-4}$"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), sharey=True)
    x_arr = np.array(x_grid) / 1000.0

    for ax, (nu_key, title) in zip(axes, panels):
        for loss, label, color, ls in [
            ("l2", r"PINN ($L^2$)", "tab:green", "-."),
            ("huber", "PINN (Huber)", "tab:red", "-"),
        ]:
            arr = np.array(data[(nu_key, loss)], dtype=float)
            mean_v = np.mean(arr, axis=0)
            min_v = np.min(arr, axis=0)
            max_v = np.max(arr, axis=0)
            ax.semilogy(x_arr, mean_v, ls=ls, color=color, lw=2.0, label=f"{label} (mean)")
            ax.fill_between(x_arr, min_v, max_v, color=color, alpha=0.18)

        ax.axvline(5.0, color="black", ls=":", lw=1.1)
        ax.text(2.5, 0.13, "Phase 1\nAdam", ha="center", va="top", fontsize=8.5, color="dimgray")
        ax.text(7.75, 0.13, "Phase 2\nL-BFGS", ha="center", va="top", fontsize=8.5, color="dimgray")
        ax.set_title(title)
        ax.set_xlabel(r" Adam Epochs / ($5 + \text{L-BFGS Evals}$) [$\times 10^3$]")
        ax.set_ylim(5e-7, 0.20)
        ax.grid(True, which="both", alpha=0.28)

    axes[0].set_ylabel(r"Initial-Condition MSE $\mathcal{L}_{\mathrm{IC}}$ (shaded: 5-seed min--max)")
    axes[0].legend(loc="lower left", frameon=True)
    fig.tight_layout()
    out = "figures/ic_loss_trajectories.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"[saved] {out}")


if __name__ == "__main__":
    make_fig_fdm()
    make_fig_profiles()
    make_fig_heatmaps()
    make_fig_ic_trajectories()
    make_sweep_summary()
    print("\nAll 4 new paper figures generated successfully!")