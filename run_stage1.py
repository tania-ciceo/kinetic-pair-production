"""
Stage 1: reproduce Prakapenia & Vereshchagin 2024 pair luminosity.

Saves the .npz before the summary and plots, prints a rate summary that needs
no external module, and does not let an error in the diagnostics or plotting
step affect the saved run.

Recommended launch (survives terminal close, logs everything):
    nohup python scripts/run_stage1.py > run_z40.log 2>&1 &
Then check progress with:  tail run_z40.log
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

from electrosphere import Simulation, SimulationConfig

M_E_MEV = 0.5109989461

# Prakapenia & Vereshchagin 2024, ApJ 963:149, Table 1 (eps_F=20 MeV, t=17)
#   T_S/m_e : (N_dot [s^-1], L_pair [erg/s])
PRAKAPENIA_2024 = {
    1.5: (7.0e54, 1.0e50),
    3.0: (8.0e54, 2.0e50),
    5.0: (3.0e55, 1.0e51),
    7.0: (6.0e55, 4.0e51),
    9.0: (2.0e56, 1.0e52),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--T',          type=float, default=3.0)
    ap.add_argument('--eps_F',      type=float, default=20.0, help='MeV')
    ap.add_argument('--t_end',      type=float, default=17.0)
    ap.add_argument('--Nz',         type=int,   default=400)
    ap.add_argument('--Np',         type=int,   default=400)
    ap.add_argument('--Np_perp',    type=int,   default=100)
    ap.add_argument('--zmax',       type=float, default=40.0)
    ap.add_argument('--pmax',       type=float, default=60.0)
    ap.add_argument('--p_perp_max', type=float, default=8.0)
    ap.add_argument('--dt',         type=float, default=2.0e-3)
    ap.add_argument('--snap_dt',    type=float, default=1.0)
    ap.add_argument('--no_clamp',   action='store_true', help='disable f clip to [0,1]')
    ap.add_argument('--reduced_vz', action='store_true',
                    help='use reduced v_z=p_z/sqrt(p_z^2+1) instead of the full velocity')
    ap.add_argument('--specular',   action='store_true',
                    help='reflecting wall at z=0 (control case, no inflation) '
                         'instead of interior thermal bath')
    ap.add_argument('--seed_outflow', action='store_true',
                    help='off-equilibrium seed: zero incoming unbound electrons '
                         '(H>=1, p_z<0) in initial F_minus to trigger inflation')
    ap.add_argument('--nu_z',       type=float, default=0.0,
                    help='numerical z-diffusion coeff per step (von Neumann number; '
                         'try 1e-3..1e-2). Tests whether scheme diffusion drives inflation.')
    ap.add_argument('--nu_p',       type=float, default=0.0,
                    help='numerical p_z-diffusion coeff per step (try 1e-3..1e-2)')
    ap.add_argument('--source_boost', type=float, default=1.0,
                    help='diagnostic: multiply the Schwinger pair-creation rate by this '
                         'factor (e.g. 28 to mimic the numerically enhanced rate). Tests '
                         'whether a higher rate drives field inflation in the spline scheme.')
    ap.add_argument('--scheme_z',   choices=['spline', 'upwind'], default='spline',
                    help="z-advection: 'spline' (diffusion-free, default) or 'upwind'")
    ap.add_argument('--scheme_p',   choices=['spline', 'upwind'], default='spline',
                    help="p_z-advection: 'spline' (default) or 'upwind' (the scheme class of Prakapenia & Vereshchagin 2024)")
    ap.add_argument('--scheme',     choices=['spline', 'upwind'], default=None,
                    help='set BOTH scheme_z and scheme_p at once (overrides them)')
    ap.add_argument('--collisions', action='store_true',
                    help='enable RTA (relaxation-time) collisions: relax toward local '
                         'equilibrium each step (electrons -> static Fermi sea, positrons '
                         '-> 0); tau(z) is density-dependent, from n_e(z)')
    ap.add_argument('--tau_scale',  type=float, default=1.0,
                    help='scale tau (1.0 = physical Thomson estimate; <1 stronger, '
                         '>1 weaker collisions). ~0.44 reproduces the paper tau(surface)~1.1; '
                         'use e.g. 0.15/0.44/1.3 for the tau-scan.')
    ap.add_argument('--out',        default='run_T3_z40.npz')
    args = ap.parse_args()

    cfg = SimulationConfig(
        Nz=args.Nz, Np=args.Np, Np_perp=args.Np_perp,
        z_max=args.zmax, p_max=args.pmax, p_perp_max=args.p_perp_max,
        T=args.T, eps_F=args.eps_F / M_E_MEV, dt=args.dt,
        clamp=(not args.no_clamp), full_vz=(not args.reduced_vz),
        bc_z0=('specular' if args.specular else 'bath'),
        seed_outflow=args.seed_outflow,
        nu_z=args.nu_z, nu_p=args.nu_p,
        source_boost=args.source_boost,
        scheme_z=(args.scheme or args.scheme_z),
        scheme_p=(args.scheme or args.scheme_p),
    )

    print(f'=== Stage 1: T={args.T} m_e, eps_F={args.eps_F} MeV, '
          f'Nz={args.Nz}, Np={args.Np}, Np_perp={args.Np_perp}, '
          f'zmax={args.zmax}, clamp={not args.no_clamp}, '
          f'full_vz={not args.reduced_vz}, '
          f'bc_z0={"specular" if args.specular else "bath"}, '
          f'seed_outflow={args.seed_outflow}, '
          f'scheme_z={args.scheme or args.scheme_z}, '
          f'scheme_p={args.scheme or args.scheme_p}, '
          f'nu_z={args.nu_z}, nu_p={args.nu_p}, source_boost={args.source_boost}, '
          f'collisions={args.collisions}, tau_scale={args.tau_scale} ===', flush=True)

    t0 = time.time()
    sim = Simulation(cfg)

    # Optional RTA collisions: relax toward local equilibrium each step
    # (electrons -> static Fermi sea f0 = F_minus_static, positrons -> 0), with a
    # density-dependent tau(z) built from bg.n_e_static. Attached via the
    # sim.collision_op hook; when --collisions is absent the hook stays None and
    # the run is byte-identical to the collisionless baseline.
    if args.collisions:
        from electrosphere.collisions import make_rta_collision
        sim.collision_op = make_rta_collision(sim, tau_scale=args.tau_scale)

    sim.run(t_end=args.t_end, snap_dt=args.snap_dt)
    print(f'\n  Wall time: {time.time()-t0:.1f} s ({(time.time()-t0)/60:.2f} min)', flush=True)

    # ---------- SAVE FIRST (nothing below can lose the data) ----------
    if args.out:
        try:
            h, bg = sim.history, sim.bg
            print(f'  saving {args.out} ...', flush=True)
            # Save only the FINAL distribution snapshot (all the profile analysis
            # ever uses). Shape (1,Nz,Np,Npp) so scripts that take [-1] still work.
            # This keeps the file ~60 MB instead of ~3 GB.
            Fp_last = np.array(h.Fp_snapshots[-1])[None] if h.Fp_snapshots else np.empty(0)
            Fm_last = np.array(h.Fm_snapshots[-1])[None] if h.Fm_snapshots else np.empty(0)
            np.savez_compressed(
                args.out,
                z=bg.z, p=bg.p, p_perp=bg.p_perp,
                E_static=bg.E_static, Phi=bg.Phi, ne_static=bg.n_e_static,
                T=cfg.T, eps_F=cfg.eps_F,
                t=np.array(h.t), rate=np.array(h.rate), peakE=np.array(h.peakE),
                E_snapshots=np.array(h.E_snapshots) if h.E_snapshots else np.empty(0),
                Fp_snapshots=Fp_last, Fm_snapshots=Fm_last,
                collisions=np.array(bool(args.collisions)),
                tau_scale=np.array(float(args.tau_scale)),
            )
            print(f'  saved {args.out}', flush=True)
        except Exception:
            print('  Error: save failed:'); traceback.print_exc()

    # ---------- built-in summary (no external deps) ----------
    r = np.array(sim.history.rate)
    print('\n==================== summary ====================')
    print(f'  init  dN/dt = {r[0]:.3e} s^-1')
    print(f'  final dN/dt = {r[-1]:.3e} s^-1')
    print(f'  mean  dN/dt = {r.mean():.3e} s^-1')
    print(f'  peak |E|/Ec : {sim.history.peakE[0]:.2f} -> {sim.history.peakE[-1]:.2f}')
    if args.collisions:
        print(f'  collisions  : ON  (tau_scale={args.tau_scale:g})')
    ref = PRAKAPENIA_2024.get(args.T)
    if ref:
        print(f'  paper Table 1 (T={args.T}): N_dot = {ref[0]:.1e} s^-1, L = {ref[1]:.1e} erg/s')
        print(f'  final / paper N_dot = {r[-1]/ref[0]:.3f}   '
              f'({ref[0]/r[-1]:.1f}x below target)')
    print('=================================================', flush=True)

    # ---------- optional diagnostics (never fatal) ----------
    try:
        from electrosphere import diagnostics
        diagnostics.summary(sim.history, sim.bg.z, sim.bg.p, sim.bg.p_perp,
                            sim.bg.E_static, Prakapenia_ref=ref)
    except Exception:
        print('  (diagnostics.summary skipped -- error below, not fatal:)')
        traceback.print_exc()

    try:
        from electrosphere import diagnostics
        diagnostics.make_plots(sim.history, sim.bg.z, sim.bg.p, sim.bg.p_perp,
                               sim.bg.E_static, outdir=f'./plots_T{args.T:.1f}', T=args.T)
    except Exception as e:
        print(f'  (plots skipped: {e})')


if __name__ == '__main__':
    main()