from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def generate_reference(nx: int = 256, nt: int = 101, nu: float = 0.01 / np.pi,
                       rtol: float = 1e-9, atol: float = 1e-11):
    """Method-of-lines reference using second-order centered differences and BDF."""
    # Legacy module retained for compatibility; package implementation is preferred.
    x = np.linspace(-1.0, 1.0, nx)
    t = np.linspace(0.0, 1.0, nt)
    dx = x[1] - x[0]
    initial = -np.sin(np.pi * x[1:-1])
    def rhs(_, inner):
        u = np.zeros(nx); u[1:-1] = inner
        ux = (u[2:] - u[:-2]) / (2 * dx)
        uxx = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        return -u[1:-1] * ux + nu * uxx
    sol = solve_ivp(rhs, (0.0, 1.0), initial, t_eval=t, method="BDF", rtol=rtol, atol=atol)
    if not sol.success: raise RuntimeError(sol.message)
    values = np.zeros((nt, nx)); values[:, 1:-1] = sol.y.T
    return t, x, values
