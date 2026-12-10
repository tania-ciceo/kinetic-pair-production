#!/usr/bin/env python3
"""
run_production.py -- production runs that save the data for every figure.

It takes the same physics flags as scripts/run_stage1.py but keeps no full
snapshots in memory. At every snapshot it reduces the distributions on the
GPU to small profiles, appends them to the history, and checkpoints the
history to disk, so a run that stops midway loses at most one snapshot
interval. The output holds the reduced profiles and their time series.

    # 1. seconds, checks the whole pipeline on a tiny grid
    python scripts/run_production.py --smoke

    # 2. a minute or two, measures speed on this GPU and projects the full run
    python scripts/run_production.py --T 3 --zmax 120 --Nz 1536 --Np 512 \\
        --Np_perp 128 --estimate 200

    # 3. a production run
    nohup python scripts/run_production.py --T 3 --zmax 120 --Nz 1536 \\
        --Np 512 --Np_perp 128 --seed_outflow > run_T3.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

_trapz = getattr(np, 'trapezoid', None) or np.trapz   # numpy 1.x has only trapz

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

M_E_MEV = 0.5109989461
M_E_ERG = 8.1871057769e-7
N_EPS = 160            # energy bins of the positron spectrum
EPS_MAX = 60.0         # upper edge of the energy bins, m_e c^2
Z_SLICES = (0.0, 0.25, 0.5, 1.0, 2.0)   # heights for the electron slices, lambda_C
Z_CUT = 20.0                  # lambda_C, the creation beyond this is reported separately
Z_PLANES = (5.0, 10.0, 20.0)  # lambda_C, planes where the outgoing spectrum is recorded


def trap_w(x):
    """Trapezoid weights, identical to those of the solver."""
    x = np.asarray(x, float)
    if x.size == 1:
        return np.ones(1)
    w = np.empty_like(x)
    w[1:-1] = 0.5 * (x[2:] - x[:-2])
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    return w


class Reducer:
    """
    Momentum-space reductions, run wherever the arrays live. xp is cupy on the
    GPU and numpy for testing. Every profile is one tensordot against a
    precomputed (Np, Np_perp) weight, so no full-size temporary is created.
    """

    def __init__(self, xp, z, p, pt, full_vz=True, z_slices=Z_SLICES):
        self.xp = xp
        self.z, self.p, self.pt = (np.asarray(a, float) for a in (z, p, pt))
        w_z, w_pz, w_perp = trap_w(z), trap_w(p), trap_w(pt)
        PZ, PT = np.meshgrid(self.p, self.pt, indexing='ij')
        eps = np.sqrt(PZ**2 + PT**2 + 1.0)
        vz = PZ / eps if full_vz else PZ / np.sqrt(PZ**2 + 1.0)
        Wn = w_pz[:, None] * (self.pt * w_perp)[None, :] / (2.0 * np.pi**2)

        self.eps = eps
        self.Wn_host = Wn
        self.w_z = xp.asarray(w_z)
        self.Wn = xp.asarray(Wn)                       # number density
        self.We = xp.asarray(Wn * eps)                 # energy density
        self.Wfe = xp.asarray(Wn * eps * vz)           # energy flux along z
        out = (vz > 0).astype(float)
        self.Wfn_out = xp.asarray(Wn * vz * out)       # outgoing number flux
        self.Wfe_out = xp.asarray(Wn * eps * vz * out) # outgoing energy flux
        self.Wn_vz_out_host = Wn * vz * out

        self.edges = np.linspace(1.0, min(EPS_MAX, float(eps.max())), N_EPS + 1)
        self.eps_mid = 0.5 * (self.edges[1:] + self.edges[:-1])
        # always include the wall cell (pinned by the bath) and the first free
        # cell next to it, then the requested heights, without duplicates
        ks = [0, 1] + [int(np.argmin(np.abs(self.z - zs))) for zs in z_slices]
        self.k_slices = sorted(set(ks))
        # planes inside the box for the outgoing spectrum, kept only if they
        # lie inside this box
        self.z_planes = [zp for zp in Z_PLANES if zp < self.z[-1]]
        self.k_planes = [int(np.argmin(np.abs(self.z - zp))) for zp in self.z_planes]
        self.j0 = int(np.argmin(np.abs(self.p)))

    def _prof(self, F, W):
        return self.xp.tensordot(F, W, axes=([1, 2], [0, 1]))

    def _host(self, a):
        return a.get() if hasattr(a, 'get') else np.asarray(a)

    def _hist(self, weights):
        s, _ = np.histogram(self.eps.ravel(), bins=self.edges,
                            weights=np.asarray(weights).ravel())
        return s / np.diff(self.edges)

    def static_profiles(self, Fm_static):
        """Profiles of the static sea, subtracted to get the electron deviation."""
        self.nm_static = self._prof(Fm_static, self.Wn)
        self.em_static = self._prof(Fm_static, self.We)
        self.fm_static_slices = np.stack(
            [self._host(Fm_static[k, :, 0]) for k in self.k_slices])

    def rate_profile(self, Fp, Fm, E, g_pz, chunk=64, positron_blocking=True):
        """
        Pair-creation rate per unit height, dNdot/dz in natural units, the
        z-resolved version of numerics.compute_total_rate_cupy (same rate
        formula, same clipped Pauli factor 1 - f_+ - f_-, same g_pz and
        weights). Its integral with w_z is the total rate the solver reports.
        Done in slabs of `chunk` heights so it needs little extra memory.
        """
        xp = self.xp
        pt = xp.asarray(self.pt)
        absE = xp.abs(E)
        safe = xp.where(absE > 1e-12, absE, 1.0)
        r3 = safe[:, None] * xp.abs(xp.log(-xp.expm1(-xp.pi * (pt**2 + 1.0)[None, :]
                                                      / safe[:, None])))
        r3 = xp.where(absE[:, None] > 1e-12, r3, 0.0)                 # (Nz, Np_perp)
        W = xp.asarray(g_pz)[:, None] * self.Wn                       # (Np, Np_perp)
        out = xp.empty(Fp.shape[0])
        for a in range(0, Fp.shape[0], chunk):
            b = min(a + chunk, Fp.shape[0])
            fp = xp.clip(Fp[a:b], 0.0, 1.0) if positron_blocking else 0.0
            blk = xp.maximum(0.0, 1.0 - fp - xp.clip(Fm[a:b], 0.0, 1.0))
            out[a:b] = xp.sum(blk * r3[a:b, None, :] * W[None], axis=(1, 2))
        return self._host(out)

    def snapshot(self, Fp, Fm, E=None, g_pz=None):
        """All per-snapshot quantities, returned as small host arrays."""
        h = self._host
        n_plus = self._prof(Fp, self.Wn)
        e_plus = self._prof(Fp, self.We)
        L_plus = self._prof(Fp, self.Wfe)
        n_mdev = self._prof(Fm, self.Wn) - self.nm_static
        e_mdev = self._prof(Fm, self.We) - self.em_static
        L_minus = self._prof(Fm, self.Wfe)

        Fp_z = h(self.xp.tensordot(self.w_z, Fp, axes=(0, 0)))   # (Np, Np_perp)
        wgt = Fp_z * self.Wn_host
        n_tot = float(wgt.sum())
        mean_eps = float((wgt * self.eps).sum() / n_tot) if n_tot > 0 else 0.0

        Fw = Fp[-1]                                                # outer wall
        fn = float(h((Fw * self.Wfn_out).sum()))
        fe = float(h((Fw * self.Wfe_out).sum()))

        return dict(
            n_plus_z=h(n_plus), e_plus_z=h(e_plus), L_plus_z=h(L_plus),
            n_minus_dev_z=h(n_mdev), e_minus_dev_z=h(e_mdev), L_minus_z=h(L_minus),
            spectrum=self._hist(wgt), mean_eps=mean_eps, n_plus_tot=n_tot,
            exit_spectrum=self._hist(h(Fw) * self.Wn_vz_out_host),
            # spectrum of the positrons crossing each plane outward, the
            # physical counterpart of exit_spectrum, free of the wall layer
            plane_spectra=(np.stack([self._hist(h(Fp[k]) * self.Wn_vz_out_host)
                                     for k in self.k_planes])
                           if self.k_planes else np.zeros((0, N_EPS))),
            wall_flux_n=fn, wall_flux_e=fe,
            eps_exit=fe / fn if fn > 0 else 0.0,
            fm_slices=np.stack([h(Fm[k, :, 0]) for k in self.k_slices]),
            # positron occupation at the same heights, and the rate the
            # source would give if the positrons blocked nothing
            fp_slices=np.stack([h(Fp[k, :, 0]) for k in self.k_slices]),
            rate_z_eonly=(self.rate_profile(Fp, Fm, E, g_pz, positron_blocking=False)
                          if E is not None else np.zeros(Fp.shape[0])),
            rate_z=(self.rate_profile(Fp, Fm, E, g_pz) if E is not None
                    else np.zeros(Fp.shape[0])),
        )


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    a = ap.add_argument
    a('--T', type=float, default=3.0)
    a('--eps_F', type=float, default=20.0, help='MeV')
    a('--t_end', type=float, default=17.0)
    a('--Nz', type=int, default=512)
    a('--Np', type=int, default=512)
    a('--Np_perp', type=int, default=128)
    a('--zmax', type=float, default=40.0)
    a('--pmax', type=float, default=60.0)
    a('--p_perp_max', type=float, default=8.0)
    a('--dt', type=float, default=2.0e-3)
    a('--snap_dt', type=float, default=1.0)
    a('--no_clamp', action='store_true')
    a('--reduced_vz', action='store_true')
    a('--specular', action='store_true')
    a('--seed_outflow', action='store_true')
    a('--nu_z', type=float, default=0.0)
    a('--nu_p', type=float, default=0.0)
    a('--source_boost', type=float, default=1.0)
    a('--scheme_z', choices=['spline', 'upwind'], default='spline')
    a('--scheme_p', choices=['spline', 'upwind'], default='spline')
    a('--scheme', choices=['spline', 'upwind'], default=None)
    a('--collisions', action='store_true')
    a('--tau_scale', type=float, default=1.0)
    a('--save_full', action='store_true',
      help='also save the final full F_plus, F_minus (large)')
    a('--out', default=None, help='default: run_T{T}_z{zmax}[_coll].npz')
    a('--smoke', action='store_true', help='tiny grid, seconds, checks everything')
    a('--estimate', type=int, default=0, metavar='N',
      help='take N steps at the requested grid, print the projected wall time, stop')
    return ap


def config_from(args):
    from electrosphere import SimulationConfig
    return SimulationConfig(
        Nz=args.Nz, Np=args.Np, Np_perp=args.Np_perp,
        z_max=args.zmax, p_max=args.pmax, p_perp_max=args.p_perp_max,
        T=args.T, eps_F=args.eps_F / M_E_MEV, dt=args.dt,
        clamp=not args.no_clamp, full_vz=not args.reduced_vz,
        bc_z0='specular' if args.specular else 'bath',
        seed_outflow=args.seed_outflow, nu_z=args.nu_z, nu_p=args.nu_p,
        source_boost=args.source_boost,
        scheme_z=args.scheme or args.scheme_z,
        scheme_p=args.scheme or args.scheme_p)


def default_out(args):
    tag = '_coll' if args.collisions else ''
    return f'run_T{args.T:g}_z{args.zmax:g}{tag}.npz'


def save(path, sim, red, hist, args, final=True):
    bg = sim.bg
    tt = np.array(hist['t'])
    rate = np.array(hist['rate'])
    stack = lambda k: np.array([s[k] for s in hist['snaps']])
    last = hist['snaps'][-1]
    f_static_surf = red.fm_static_slices[0]
    out = dict(
        # same keys as the reduced files
        z=bg.z, p=bg.p, p_perp=bg.p_perp, T=args.T, eps_F=args.eps_F / M_E_MEV,
        t=tt, rate=rate, peakE=np.array(hist['peakE']),
        E_snapshots=np.array(hist['E']), E_static=bg.E_static,
        Phi=bg.Phi, ne_static=bg.n_e_static,
        collisions=bool(args.collisions), tau_scale=float(args.tau_scale),
        n_plus_z=last['n_plus_z'], eps_mid=red.eps_mid,
        spectrum=last['spectrum'], mean_eps=last['mean_eps'],
        n_plus_tot=last['n_plus_tot'],
        fm_surf=last['fm_slices'][0] - f_static_surf,
        fm_static_surf=f_static_surf,
        fm_dev_surf=last['fm_slices'][0] - f_static_surf,
        fm_is_full=False,
        yield_total=float(_trapz(rate, tt)) if tt.size > 1 else 0.0,
        # time series
        n_plus_zt=stack('n_plus_z'), e_plus_zt=stack('e_plus_z'),
        L_zt=stack('L_plus_z'), L_z=last['L_plus_z'],
        n_minus_dev_zt=stack('n_minus_dev_z'), e_minus_dev_zt=stack('e_minus_dev_z'),
        L_minus_zt=stack('L_minus_z'),
        spectrum_t=stack('spectrum'), mean_eps_t=stack('mean_eps'),
        exit_spectrum_t=stack('exit_spectrum'), exit_spectrum=last['exit_spectrum'],
        plane_spectra_t=stack('plane_spectra'), z_planes=np.array(red.z_planes),
        eps_exit_t=stack('eps_exit'),
        # luminosity, computed in three ways
        N_wall_t=sim.PRE * stack('wall_flux_n'),               # s^-1
        L_wall_t=sim.PRE * M_E_ERG * stack('wall_flux_e'),     # erg/s, through z_max
        L_inbox_t=stack('mean_eps') * M_E_ERG * rate,          # erg/s, in-box mean x rate
        L_exit_t=stack('eps_exit') * M_E_ERG * rate,           # erg/s, exit mean x rate
        z_slices=red.z[red.k_slices],
        fm_slices_t=stack('fm_slices'), fm_static_slices=red.fm_static_slices,
        # where the pairs are made. rate_z_t integrates (with the z weights)
        # to rate / PRE. Z_CUT splits the surface layer from the outer box,
        # where a uniform space-charge field can create pairs far from the star
        rate_z_t=stack('rate_z'),
        rate_z_eonly_t=stack('rate_z_eonly'),
        fp_slices_t=stack('fp_slices'),
        rate_outer_t=sim.PRE * np.array([_trapz(r[red.z > Z_CUT], red.z[red.z > Z_CUT])
                                         for r in stack('rate_z')]),
        Z_CUT=Z_CUT,
        PRE=sim.PRE, complete=bool(final),
        args_json=json.dumps(vars(args)),
    )
    out['L_mean'] = float(np.mean(out['L_inbox_t']))   # kept for compatibility
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)


def main():
    args = build_parser().parse_args()
    if args.smoke:
        args.Nz, args.Np, args.Np_perp = 64, 64, 16
        args.zmax, args.t_end, args.snap_dt = 8.0, 0.3, 0.1
        args.seed_outflow = True
        args.out = args.out or 'smoke_test.npz'
    args.out = args.out or default_out(args)

    import cupy as cp
    from electrosphere import Simulation

    cfg = config_from(args)
    print('parameters =', json.dumps(vars(args)), flush=True)
    sim = Simulation(cfg)
    if args.collisions:
        from electrosphere.collisions import make_rta_collision
        sim.collision_op = make_rta_collision(sim, tau_scale=args.tau_scale)

    red = Reducer(cp, sim.bg.z, sim.bg.p, sim.bg.p_perp, full_vz=not args.reduced_vz)
    red.static_profiles(sim.d_F_minus_static)
    hist = dict(t=[], rate=[], peakE=[], E=[], snaps=[])

    def record():
        hist['t'].append(sim.t)
        hist['rate'].append(sim.rate_cgs())
        hist['peakE'].append(sim.peak_E())
        hist['E'].append(cp.asnumpy(sim.d_E))
        hist['snaps'].append(red.snapshot(sim.d_F_plus, sim.d_F_minus,
                                           sim.d_E, sim.d_g_pz))

    # timing estimate
    if args.estimate:
        sim.step()                          # first step compiles the kernels
        cp.cuda.Device().synchronize()
        t0 = time.time()
        for _ in range(args.estimate):
            sim.step()
        cp.cuda.Device().synchronize()
        per = (time.time() - t0) / args.estimate
        n_total = int(np.ceil(args.t_end / args.dt))
        free, total = cp.cuda.Device().mem_info
        name = cp.cuda.runtime.getDeviceProperties(0)['name']
        name = name.decode() if isinstance(name, bytes) else name
        print(f'\n  {per*1e3:.1f} ms per step on {name}')
        print(f'  {n_total} steps to t = {args.t_end:g}  ->  about {per*n_total/3600:.2f} h')
        print(f'  GPU memory in use {(total-free)/2**30:.1f} of {total/2**30:.1f} GB')
        return

    # the run, same snapshot logic as Simulation.run
    t0 = time.time()
    record()
    t_next = sim.t
    while sim.t < args.t_end - 1e-12:
        sim.step()
        if sim.t >= t_next + args.snap_dt:
            record()
            t_next = sim.t
            el = time.time() - t0
            print(f'  t = {sim.t:7.3f} of {args.t_end:g}, rate = {hist["rate"][-1]:.3e} s^-1, '
                  f'peak |E|/E_c = {hist["peakE"][-1]:.2f}, elapsed = {el/60:.1f} min, '
                  f'remaining = {el/sim.t*(args.t_end-sim.t)/60:.1f} min', flush=True)
            try:
                save(args.out, sim, red, hist, args, final=False)
            except Exception:
                print('  Warning: checkpoint failed, continuing'); traceback.print_exc()
    if sim.t > hist['t'][-1]:
        record()
    save(args.out, sim, red, hist, args, final=True)
    print(f'\n  done in {(time.time()-t0)/60:.1f} min, saved {args.out}', flush=True)

    if args.save_full:
        full = args.out.replace('.npz', '_full.npz')
        np.savez_compressed(full, Fp=cp.asnumpy(sim.d_F_plus),
                            Fm=cp.asnumpy(sim.d_F_minus))
        print(f'  saved {full}', flush=True)

    r = np.array(hist['rate'])
    d = np.load(args.out)
    print()
    print(f'  rate at t = 0 = {r[0]:.3e} s^-1')
    print(f'  rate at t_end = {r[-1]:.3e} s^-1')
    print(f'  peak |E|/E_c = {hist["peakE"][0]:.3f} at t = 0, {hist["peakE"][-1]:.3f} at t_end')
    print(f'  mean positron energy in the box = {float(d["mean_eps"]):.2f} m_e')
    print(f'  mean energy of the escaping positrons = {float(d["eps_exit_t"][-1]):.2f} m_e')
    print(f'  luminosity at t_end through the outer wall = {float(d["L_wall_t"][-1]):.2e} erg/s')
    print(f'  luminosity at t_end from the in-box mean energy = {float(d["L_inbox_t"][-1]):.2e} erg/s')
    print(f'  luminosity at t_end from the exit mean energy = {float(d["L_exit_t"][-1]):.2e} erg/s')
    ro = d['rate_outer_t']
    print(f'  share of the rate made beyond z = {Z_CUT:g} = {ro[0]/r[0]:.1%} at t = 0, {ro[-1]/r[-1]:.1%} at t_end')
    zz = d['z']
    m = zz < Z_CUT
    act = _trapz(d['rate_z_t'][-1][m], zz[m])
    eon = _trapz(d['rate_z_eonly_t'][-1][m], zz[m])
    print(f'  share of the z < {Z_CUT:g} rate removed by positron blocking at t_end = {1 - act / eon:.1%}')
    print(f'  E/E_c at t_end = {hist["E"][-1][np.argmin(np.abs(red.z - Z_CUT))]:+.3f} at z = {Z_CUT:g}, '
          f'{hist["E"][-1][-2]:+.3f} at the outer wall', flush=True)

    if args.smoke:
        smoke_checks(args.out)


def smoke_checks(path):
    d = np.load(path)
    res = []
    def check(name, ok):
        res.append(bool(ok)); print(f'  {"passed" if ok else "failed"}  {name}')
    print('\nsmoke checks')
    check('file complete', bool(d['complete']))
    check('every array finite', all(np.all(np.isfinite(d[k])) for k in d.files
                                    if d[k].dtype.kind == 'f'))
    check('positrons start at zero', np.all(d['n_plus_zt'][0] == 0))
    check('positrons appear', d['n_plus_zt'][-1].max() > 0)
    check('initial rate positive', d['rate'][0] > 0)
    check('in-box mean energy above rest mass', d['mean_eps'] >= 1.0)
    check('wall luminosity non-negative', np.all(d['L_wall_t'] >= 0))
    check('electron slices have the right shape',
          d['fm_slices_t'].shape[1:] == (len(d['z_slices']), len(d['p'])))
    tot = np.array([_trapz(rz, d['z']) for rz in d['rate_z_t']]) * float(d['PRE'])
    check('rate profile integrates to the solver rate (0.1%)',
          np.allclose(tot, d['rate'], rtol=1e-3))
    check('switching off positron blocking never lowers the rate',
          np.all(d['rate_z_eonly_t'] >= d['rate_z_t'] - 1e-30))
    check('plane spectra recorded with the right shape',
          d['plane_spectra_t'].shape[0] == d['t'].size
          and d['plane_spectra_t'].shape[1] == d['z_planes'].size)
    check('reduced keys present',
          all(k in d.files for k in ('fm_dev_surf', 'spectrum', 'n_plus_zt', 'L_z')))
    print(f'\n  {sum(res)} of {len(res)} checks passed'
          + ('' if all(res) else ', do not start the production runs'))


if __name__ == '__main__':
    main()
