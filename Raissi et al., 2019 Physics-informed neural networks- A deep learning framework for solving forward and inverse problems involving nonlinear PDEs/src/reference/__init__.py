"""Independent stable numerical reference for viscous Burgers."""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp

def generate_reference(nx: int = 256, nt: int = 101, nu: float = 0.01 / np.pi,
                       rtol: float = 1e-8, atol: float = 1e-10):
    """Solve a second-order upwind/centered method of lines with implicit BDF."""
    # Build a regular grid; the stored field always has shape (nt, nx).
    x = np.linspace(-1.0, 1.0, nx); t = np.linspace(0.0, 1.0, nt); dx = x[1] - x[0]
    # Evolve only interior unknowns; boundary values remain exactly zero.
    initial = -np.sin(np.pi * x[1:-1])
    def rhs(_, inner):
        # Reconstruct the full field before evaluating spatial derivatives.
        u = np.zeros(nx); u[1:-1] = inner; ux = np.empty(nx - 2)
        # Use sign-aware second-order upwinding to stabilize shock convection.
        for i in range(1, nx - 1):
            if u[i] >= 0:
                ux[i-1] = ((3*u[i]-4*u[i-1]+u[i-2])/(2*dx) if i >= 2 else (u[i]-u[i-1])/dx)
            else:
                ux[i-1] = ((-3*u[i]+4*u[i+1]-u[i+2])/(2*dx) if i <= nx-3 else (u[i+1]-u[i])/dx)
        # Viscous diffusion remains a centered second-order approximation.
        uxx = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
        return -u[1:-1] * ux + nu * uxx
    sol = solve_ivp(rhs, (0.0, 1.0), initial, t_eval=t, method="BDF", rtol=rtol, atol=atol)
    # Never return a silently incomplete reference trajectory.
    if not sol.success: raise RuntimeError(sol.message)
    # Transpose solve_ivp output so indexing is values[time, space].
    values = np.zeros((nt, nx)); values[:, 1:-1] = sol.y.T
    return t, x, values
