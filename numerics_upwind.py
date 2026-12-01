"""
numerics_upwind.py -- first-order UPWIND advection, as a drop-in alternative to
the cubic-spline semi-Lagrangian advection in electrosphere/numerics.py.

The spline scheme is O(dx^4) and essentially free of numerical diffusion.
The momentum scheme of Prakapenia and Vereshchagin (2024) is first-order
upwind on a coarse grid (dp_par ~ 4), whose leading truncation error is a
diffusion term D = (1/2)|a|dx. This module runs the same physics with that
low-order scheme, so that the effect of numerical diffusion can be measured.

Upwind diffusion vanishes as dx -> 0, so a fine-grid upwind run should approach
the spline result, while a coarse-grid run (dp ~ 4) should show the diffusive
enhancement. An effect that grows as the grid is coarsened and vanishes as it
is refined is a numerical artefact.

Conventions matched to electrosphere/numerics.py:
  * z-advection uses a HALF step (v_z * 0.5 * dt), called twice per Strang step,
    exactly like z_advect_cupy / the z_eval_kernel.
  * v_z is the full 2-D velocity v_z(p_z,p_perp) = p_z/sqrt(p_z^2+p_perp^2+1),
    shape (Np, Np_perp).
  * z=0 boundary by bc_mode: 0=absorb (positrons), 1=specular (reflect -p_z row),
    2=bath (inject f0_bath = f^(0)(0,p_z,p_perp)). z=z_max: free outflow (0).
  * p_z-advection uses a FULL step (sign*E*dt); sign=+1 positrons, -1 electrons;
    zero-extension at |p_z|=p_max.

`xp` is the array module: pass cupy on the GPU (default), numpy for testing.
First-order upwind is stable for Courant number |c| <= 1. With dt = 2e-3 and
dz ~ 0.04-0.1, c ~ 1e-2, well inside the stable regime.
"""
from __future__ import annotations

try:
    import cupy as _cp
except ImportError:
    _cp = None


def z_advect_upwind(F, v_z, dz, dt, bc_mode, f0_bath, xp=_cp):
    """First-order upwind z-advection by v_z * (dt/2). Returns a new array.

    F        : (Nz, Np, Np_perp)
    v_z      : (Np, Np_perp)   full 2-D velocity p_z/sqrt(p_z^2+p_perp^2+1)
    bc_mode  : 0 absorb | 1 specular | 2 bath
    f0_bath  : (Np, Np_perp)   equilibrium slice f^(0)(z=0), used iff bc_mode==2
    """
    c = (v_z * (0.5 * dt / dz))[None, :, :]          # (1,Np,Npp) signed Courant

    # backward difference dB[i] = F[i] - F[i-1]   (donor for v_z > 0)
    dB = xp.empty_like(F)
    dB[1:] = F[1:] - F[:-1]
    # ghost at i=0 (the z<0 cell), only consumed where v_z>0:
    if bc_mode == 2:                                  # bath: interior reservoir
        ghost = xp.broadcast_to(f0_bath, F.shape[1:])
    elif bc_mode == 1:                                # specular: reflect -p_z row
        ghost = F[0, ::-1, :]
    else:                                             # absorb
        ghost = xp.zeros(F.shape[1:], dtype=F.dtype)
    dB[0] = F[0] - ghost

    # forward difference dF[i] = F[i+1] - F[i]   (donor for v_z < 0)
    dFwd = xp.empty_like(F)
    dFwd[:-1] = F[1:] - F[:-1]
    dFwd[-1] = 0.0 - F[-1]                            # free outflow above z_max

    vz = v_z[None, :, :]
    diff = xp.where(vz > 0.0, dB, dFwd)
    return F - c * diff


def p_advect_upwind(F, E, dp, sign, dt, xp=_cp):
    """First-order upwind p_z-advection by sign*E*dt (full step). Returns new array.

    F    : (Nz, Np, Np_perp)
    E    : (Nz,)        field; advection speed in p_z is a = sign*E
    sign : +1 positrons (dp_z/dt=+E), -1 electrons (dp_z/dt=-E)
    Zero-extension at |p_z| = p_max.
    """
    c = (sign * E * (dt / dp))[:, None, None]         # (Nz,1,1) signed Courant

    dB = xp.empty_like(F)                             # backward (a>0): F[j]-F[j-1]
    dB[:, 1:, :] = F[:, 1:, :] - F[:, :-1, :]
    dB[:, 0, :] = F[:, 0, :]                          # ghost below p_min = 0

    dFwd = xp.empty_like(F)                           # forward (a<0): F[j+1]-F[j]
    dFwd[:, :-1, :] = F[:, 1:, :] - F[:, :-1, :]
    dFwd[:, -1, :] = -F[:, -1, :]                     # ghost above p_max = 0

    diff = xp.where(c > 0.0, dB, dFwd)
    return F - c * diff


# ----------------------------------------------------------------------------
# numpy self-test: advection should translate at the right speed AND broaden
# (the upwind numerical diffusion). Run:  python numerics_upwind.py
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import numpy as np

    def moments(prof, x):
        m0 = prof.sum()
        mean = (prof * x).sum() / m0
        var = (prof * (x - mean) ** 2).sum() / m0
        return m0, mean, var

    # ---- z-advection test: bath BC, single momentum cell with v_z = +0.5 ----
    Nz, Np, Npp = 400, 1, 1
    z = np.linspace(0, 40, Nz)
    dz = z[1] - z[0]
    F = np.exp(-((z - 10.0) ** 2) / 2.0)[:, None, None].copy()
    v_z = np.array([[0.5]])                       # outward
    f0 = np.array([[0.0]])
    dt = 2e-3
    steps = 4000                                  # total advect time = steps*dt/... (half each call)
    m0_0, mean0, var0 = moments(F[:, 0, 0], z)
    for _ in range(steps):
        F = z_advect_upwind(F, v_z, dz, dt, bc_mode=2, f0_bath=f0, xp=np)
    m0_1, mean1, var1 = moments(F[:, 0, 0], z)
    # each call advances v_z*dt/2; over `steps` calls => distance v_z*dt/2*steps
    expect = 0.5 * 0.5 * dt * steps
    print("[z-advect] v_z=+0.5, %d half-steps" % steps)
    print("  peak moved: %.3f   (expected ~%.3f)" % (mean1 - mean0, expect))
    print("  variance:   %.3f -> %.3f   (grew = upwind diffusion, good)" % (var0, var1))
    print("  mass:       %.4f -> %.4f   (~conserved away from boundaries)" % (m0_0, m0_1))

    # ---- p-advection test: positrons (sign=+1) in E>0 should drift to +p_z ----
    Nz, Np, Npp = 1, 400, 1
    p = np.linspace(-60, 60, Np)
    dp = p[1] - p[0]
    G = np.exp(-((p - 0.0) ** 2) / 8.0)[None, :, None].copy()
    E = np.array([10.0])                          # E>0
    _, pmean0, pvar0 = moments(G[0, :, 0], p)
    for _ in range(2000):
        G = p_advect_upwind(G, E, dp, sign=+1.0, dt=dt, xp=np)
    _, pmean1, pvar1 = moments(G[0, :, 0], p)
    expect_p = 1.0 * 10.0 * dt * 2000             # a = sign*E, full step
    print("\n[p-advect] positrons, E=+10, 2000 full steps")
    print("  peak moved in p_z: %+.2f  (expected ~%+.2f, i.e. accelerated +)" % (pmean1 - pmean0, expect_p))
    print("  variance: %.2f -> %.2f  (grew = upwind diffusion)" % (pvar0, pvar1))

    # electrons (sign=-1) in same E>0 should drift to -p_z
    G = np.exp(-((p - 0.0) ** 2) / 8.0)[None, :, None].copy()
    for _ in range(2000):
        G = p_advect_upwind(G, E, dp, sign=-1.0, dt=dt, xp=np)
    _, emean1, _ = moments(G[0, :, 0], p)
    print("  electrons drift in p_z: %+.2f  (expected negative)" % (emean1 - pmean0))
    print("\nIf peaks move the right way and variances grow, the scheme is correct.")