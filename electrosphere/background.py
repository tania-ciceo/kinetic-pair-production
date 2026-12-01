"""
Static background for the electrosphere.

Computes:
  Phi(z)         -- dimensionless electrostatic potential
  E_static(z)    -- analytic electric field from first integral
  n_e_static(z)  -- net electron density (Fermi sea integrated)
  F_-^(0)(z, pz, p_perp) -- the exact 3D Fermi-Dirac distribution
  dF/dpz         -- analytic derivative needed by the linear-response term

References for the analytic formulas: docs/equations.md sections 2 and 3.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.integrate import quad

ALPHA = 1.0 / 137.035999084
PI = np.pi


@dataclass
class Background:
    z: np.ndarray              # (Nz,)
    p: np.ndarray              # (Np,)
    p_perp: np.ndarray         # (Np_perp,)
    T: float
    eps_F: float               # in m_e units
    Phi: np.ndarray            # (Nz,)
    E_static: np.ndarray       # (Nz,)
    n_e_static: np.ndarray     # (Nz,)
    F_minus_static: np.ndarray # (Nz, Np, Np_perp)
    dF_minus_static_dp: np.ndarray  # (Nz, Np, Np_perp)
    v_z: np.ndarray            # (Np,) precomputed
    Phi_q: float
    j0: int                    # index of p_z = 0


def E_of_Phi(Phi: np.ndarray, T: float) -> np.ndarray:
    """Analytic first integral of Poisson: tilde-E(Phi)."""
    return np.sqrt((2.0*ALPHA/(3.0*PI)) *
                   (Phi**4 + 2.0*PI**2 * T**2 * Phi**2))


def _ne_integrand(p, mu, T):
    E = np.sqrt(p**2 + 1.0)
    if (E - mu)/T > 500:
        return 0.0
    return p**2 / (np.exp((E - mu)/T) + 1.0)


def ne_of_Phi(Phi: np.ndarray, T: float) -> np.ndarray:
    """Net electron density given Phi (numerical integration)."""
    res = np.zeros_like(Phi)
    # Handle scalar or array
    is_scalar = np.isscalar(Phi)
    Phi_arr = np.atleast_1d(Phi)
    for i, mu in enumerate(Phi_arr):
        val, _ = quad(_ne_integrand, 0.0, np.inf, args=(mu, T), limit=100)
        res[i] = val / PI**2
    return res[0] if is_scalar else res


def Phi_0(eps_F: float, T: float) -> float:
    """Surface potential from interior-exterior matching."""
    pi2T2 = PI*PI * T*T
    Phi_q = eps_F
    return Phi_q * (3.0*Phi_q*Phi_q + 2.0*pi2T2) / (4.0*(Phi_q*Phi_q + pi2T2))


def solve_Phi_profile(eps_F: float, T: float, z_max: float, Nz: int) -> tuple[np.ndarray, np.ndarray]:
    """Integrate dPhi/dz = -E(Phi) with RK4 from Phi(0) = Phi_0(eps_F, T)."""
    z = np.linspace(0.0, z_max, Nz)
    dz = z[1] - z[0]
    Phi = np.zeros(Nz)
    Phi[0] = Phi_0(eps_F, T)

    for i in range(1, Nz):
        phi = Phi[i-1]
        k1 = -E_of_Phi(np.array(phi), T)
        k2 = -E_of_Phi(np.array(phi + 0.5*dz*k1), T)
        k3 = -E_of_Phi(np.array(phi + 0.5*dz*k2), T)
        k4 = -E_of_Phi(np.array(phi + dz*k3), T)
        new_phi = phi + dz/6.0 * (k1 + 2.0*k2 + 2.0*k3 + k4)
        Phi[i] = max(float(new_phi), 0.0)

    return z, Phi


def compute_F_minus_static(p_grid: np.ndarray, p_perp_grid: np.ndarray, Phi: np.ndarray, T: float):
    """
    F_-^(0)(z, p_z, p_perp) = 1.0 / (exp((E - mu)/T) + 1)
    with mu = Phi(z).
    Also computes the analytic d/dp_z derivative.
    """
    Nz = Phi.shape[0]
    Np = p_grid.shape[0]
    Np_perp = p_perp_grid.shape[0]
    F = np.zeros((Nz, Np, Np_perp))
    dF = np.zeros((Nz, Np, Np_perp))
    
    # E_3D shape: (Np, Np_perp)
    PZ, PPERP = np.meshgrid(p_grid, p_perp_grid, indexing='ij')
    E_3D = np.sqrt(PZ**2 + PPERP**2 + 1.0)

    for i in range(Nz):
        mu = Phi[i]
        xi = (E_3D - mu) / T
        
        # stable sigmoid
        sigmoid = np.where(xi > 500, 0.0, 1.0 / (1.0 + np.exp(xi)))
        F[i, :, :] = sigmoid
        
        # dF/dp_z = d/dp_z (1 / (exp(xi) + 1)) = -1/(1+exp(xi))^2 * exp(xi) * (1/T) * (p_z / E_3D)
        # Or equivalently: -F * (1 - F) * (p_z / E_3D) / T
        dF[i, :, :] = -sigmoid * (1.0 - sigmoid) * (PZ / E_3D) / T

    return F, dF


def build_background(T: float, eps_F: float, z_max: float, Nz: int,
                     p_max: float, Np: int, p_perp_max: float, Np_perp: int) -> Background:
    """High-level constructor.  Returns a populated Background."""
    z, Phi = solve_Phi_profile(eps_F, T, z_max, Nz)
    E_static = E_of_Phi(Phi, T)
    n_e_static = ne_of_Phi(Phi, T)
    p = np.linspace(-p_max, p_max, Np)
    
    # p_perp is from 0 to p_perp_max (Wait, we can just use linear spacing, or log)
    # The paper says d^3p integration. We can just use linearly spaced p_perp
    p_perp = np.linspace(0.0, p_perp_max, Np_perp)
    
    F_minus_static, dF = compute_F_minus_static(p, p_perp, Phi, T)
    v_z = p / np.sqrt(p*p + 1.0)
    # find the index closest to p_z = 0
    j0 = int(np.argmin(np.abs(p)))

    return Background(
        z=z, p=p, p_perp=p_perp, T=T, eps_F=eps_F,
        Phi=Phi, E_static=E_static, n_e_static=n_e_static,
        F_minus_static=F_minus_static,
        dF_minus_static_dp=dF,
        v_z=v_z, Phi_q=eps_F, j0=j0,
    )
