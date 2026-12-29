import numpy as np
import os
from numpy.polynomial.hermite import hermgauss
import sys


def exact_burgers_cole_hopf(x, t, nu=0.01 / np.pi, n_quad=128):
    """
    Exact solution of 1D viscous Burgers' equation:
        u_t + u * u_x = nu * u_xx,   x in [-1, 1], t in [0, 1]
        u(x, 0) = -sin(pi * x),      u(-1, t) = u(1, t) = 0
    Evaluated via Gauss-Hermite quadrature of the Cole-Hopf integral
    with log-sum-exp stabilization for small viscosities.
    """
    x = np.asarray(x, dtype=np.float64)
    if t == 0.0:
        return -np.sin(np.pi * x)

    y, w = hermgauss(n_quad)

    arg = x[:, None] - np.sqrt(4.0 * nu * t) * y[None, :]

    exponent = -np.cos(np.pi * arg) / (2.0 * np.pi * nu)

    max_exp = np.max(exponent, axis=1, keepdims=True)
    stable_exp = np.exp(exponent - max_exp)

    num = np.sum(w[None, :] * np.sin(np.pi * arg) * stable_exp, axis=1)
    den = np.sum(w[None, :] * stable_exp, axis=1)

    return -num / den

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    nu = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01 / np.pi
    x = np.linspace(-1.0, 1.0, 2001)
    t = np.linspace(0.0, 1.0, 101)

    u = np.zeros((len(t), len(x)), dtype=np.float64)
    for i, ti in enumerate(t):
        u[i] = exact_burgers_cole_hopf(x, ti, nu=nu, n_quad=256)

    np.savez("data/ground_truth.npz", x=x, t=t, u=u, nu=nu)
    print(f"Saved exact Cole-Hopf ground truth to data/ground_truth.npz | shape: {u.shape}")
    print(f"any NaN? {np.isnan(u).any()} | max |u(+-1, t)|: {np.max(np.abs(u[:, [0, -1]])):.2e}")