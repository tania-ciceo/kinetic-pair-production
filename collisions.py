"""
Relaxation-time (RTA / BGK) collision operator for the electrosphere.

Adds the term   St f = -(f - f0)/tau   to the kinetic equation, applied as an
operator-split substep at the end of Simulation.step() via the sim.collision_op
hook.  Electrons relax toward the static Fermi sea  f0 = F_minus_static ; positrons
relax toward 0.

The relaxation rate is density-dependent (Thomson-cross-section estimate,
Prakapenia & Vereshchagin 2025, arXiv:2502.03094, their tau ~ (8 pi/3 alpha^2 n_e)^-1):

    nu(z) = 1/tau(z) = (8*pi/3) * alpha^2 * n_e(z)        [units of 1/tau_C]

so collisions are fast in the dense surface layer (tau ~ 1 tau_C) and vanish in
the dilute electrosphere above (collisionless) -- exactly the regime the 2024
paper assumed when it set St f = 0 for the hot-electrosphere luminosity.

The substep uses the EXACT solution of  df/dt = -(f - f0)/tau  over a step dt,

    f  <-  f0 + (f - f0) * exp(-dt * nu(z))
        =  decay * f + (1 - decay) * f0 ,   decay = exp(-dt*nu) in [0,1],

which is unconditionally stable and a convex combination of f and f0, so f stays
in [0,1] automatically -- essential because tau at the surface can be <= dt.
"""
from __future__ import annotations
import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

ALPHA = 1.0 / 137.035999084


def make_rta_collision(sim, tau_scale: float = 1.0, verbose: bool = True):
    """Build an RTA collision operator bound to an already-constructed `sim`.

    Parameters
    ----------
    sim : Simulation
        Must be constructed (sim.bg and the device arrays must exist).
    tau_scale : float
        Multiplies tau (so divides the collision rate). 1.0 = physical Thomson
        estimate; >1 weaker collisions (longer tau); <1 stronger. Use it for the
        tau-scan and to calibrate against the paper's tau(surface).

    Returns
    -------
    callable(sim, dt)  -- assign to  sim.collision_op .
    """
    if cp is None:
        raise ImportError("CuPy is required for the RTA collision operator.")

    # density-dependent collision rate nu(z) = 1/tau(z), shape (Nz,)
    n_e = np.asarray(sim.bg.n_e_static, dtype=np.float64)
    nu_z = (8.0 * np.pi / 3.0) * ALPHA**2 * n_e / float(tau_scale)

    # precompute the per-step decay (dt is constant): exp(-dt*nu), shape (Nz,1,1)
    dt = float(sim.cfg.dt)
    decay = cp.asarray(np.exp(-dt * nu_z)[:, None, None])      # in [0,1]
    one_minus_decay = 1.0 - decay                              # (Nz,1,1)

    if verbose:
        tau_surf = (1.0 / nu_z[0]) if nu_z[0] > 0 else np.inf
        tau_mid = (1.0 / nu_z[len(nu_z)//8]) if nu_z[len(nu_z)//8] > 0 else np.inf
        print(f'  RTA collisions ON: tau_scale={tau_scale:g}; '
              f'tau(surface)={tau_surf:.2f} tau_C, '
              f'tau(z~zmax/8)={tau_mid:.1f} tau_C  '
              f'(electrons -> static sea, positrons -> 0)')

    def collision_op(s, _dt):
        # electrons: f <- decay*f + (1-decay)*f0,  f0 = F_minus_static  (in place)
        s.d_F_minus *= decay
        s.d_F_minus += s.d_F_minus_static * one_minus_decay
        # positrons: f <- decay*f   (f0 = 0)
        s.d_F_plus *= decay

    return collision_op