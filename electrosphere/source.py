"""
Schwinger source for the electrosphere kinetic equation.

Pair-production rate density (Prakapenia & Vereshchagin 2023, eq. 14):

    W(E) = (E / 2 pi^2) * integral_0^inf dp p
               * |log(1 - exp(-pi*(p^2+1)/E))|

No thermal coth factor. Temperature enters only through the Pauli
blocking factor (1 - f_+ - f_-) applied separately in apply_source.

W depends only on E (not z or T), so the table is computed once and
broadcast to all z cells.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from .background import Background

PI = np.pi


def _coth_factor(p, T):
    """Bose-Einstein thermal enhancement: coth(eps_T / (2T)) = 1 + 2*n_B(eps_T).

    Limits: -> 1 as T->0 (vacuum), -> 2T/eps_T as T->inf."""
    eps = np.sqrt(p * p + 1.0)
    x = eps / (2.0 * T)
    if x > 20.0:
        return 1.0          # vacuum limit
    if x < 1e-6:
        return 1.0 / x      # high-T limit: 2T/eps
    return 1.0 / np.tanh(x)


def _integrand(p, E):
    """p * |ln[1 - exp(-pi*(p^2+1)/E)]|. Prakapenia eq. 14."""
    argx = -PI * (p * p + 1.0) / E
    log_term = np.log(-np.expm1(argx))
    return p * log_term


def _W_local(E: float, mu: float = 0.0, T: float = 1.0) -> float:
    """W(E) = (E / 2 pi^2) * integral_0^inf dp p * |ln[1-exp(-pi*(p^2+1)/E)]|.

    Prakapenia & Vereshchagin eq. 14 (the 1/2pi^2 prefactor is what makes this
    reduce to the Schwinger rate (13) without Pauli blocking).

    NOTE: this standalone table builder is NOT used by the live solver, which
    evaluates the rate on the fly per (z, p_perp) cell in
    numerics.apply_source_kernel / numerics.compute_total_rate_cupy (both with
    the same 1/2pi^2 normalization and the combined (1 - f_+ - f_-) Pauli
    factor).  Kept only as a reference / cross-check helper.
    """
    if E <= 1e-12:
        return 0.0
    p_max = max(8.0, np.sqrt(40.0 * E / PI))

    total, _ = quad(_integrand, 0.0, p_max, args=(E,), limit=80, epsrel=1e-7)

    return -(E / (2.0 * PI**2)) * total


def build_source_table(bg: Background, N_E: int = 64,
                       E_min: float = 1e-2, E_max: float = 250.0,
                       verbose: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute W(z_i, E_j) for log-spaced E values.

    Returns:
        E_grid       : (N_E,) log-spaced field values
        W_table      : (Nz, N_E) rate density
        E_grid_log   : (N_E,) precomputed log(E_grid), used by interpolator
    """
    Nz = bg.Phi.shape[0]
    E_grid = np.geomspace(E_min, E_max, N_E)
    E_grid_log = np.log(E_grid)
    # W depends only on E (no Pauli inside the p_perp integral),
    # so compute once per E value and broadcast to all z cells.
    W_1d = np.zeros(N_E)
    if verbose:
        print(f'  building W table ({N_E} E points, z-independent)...')
    for k in range(N_E):
        W_1d[k] = _W_local(E_grid[k])

    W = np.tile(W_1d, (Nz, 1))   # shape (Nz, N_E), the same row for every z
    return E_grid, W, E_grid_log
