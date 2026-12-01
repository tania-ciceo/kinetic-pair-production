#!/usr/bin/env python3
"""
evap_diag.py -- evaporation / inflation diagnostic for the electrosphere runs.

Post-processes a run_stage1 .npz and answers ONE question:
    is the electrosphere inflating, and is it driven by supra-barrier
    electron evaporation (Prakapenia & Vereshchagin 2024, Sec 4-5)?

No GPU, no electrosphere package -- pure numpy on the saved file. The density
and current normalization (1/2pi^2, full v_z = p_z/sqrt(p_z^2+p_perp^2+1))
matches electrosphere.numerics.compute_current_cupy so the numbers line up with
the live run and with energy_diag.

Saved arrays it uses:
    z, p, p_perp, Phi, E_static, ne_static, T, eps_F
    t, E_snapshots            (n_snap, Nz)        -- field history
    Fp_snapshots              (.,Nz,Np,Npp)       -- FINAL positron F_+
    Fm_snapshots              (.,Nz,Np,Npp)       -- FINAL electron DEVIATION F_- - F_-^(0)

Usage:
    python evap_diag.py run_T3_seed.npz
    python evap_diag.py run_T3_seed.npz run_T3_noseed.npz   # compare
"""
import sys
import numpy as np

PV_TARGET = {1.5: None, 3.0: 3.0, 5.0: None, 7.0: 7.0, 9.0: None}


def trap_w(x):
    """Trapezoidal integration weights (uniform or not); matches the code's
    dx-with-halved-ends rule on a uniform grid."""
    x = np.asarray(x, float)
    w = np.empty_like(x)
    if x.size == 1:
        w[0] = 1.0
        return w
    w[1:-1] = 0.5 * (x[2:] - x[:-2])
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    return w


def moments(f, vz, w_pz, p_perp, w_perp):
    """(n(z), Gamma(z)) for f[z,pz,pp].
       n     = (1/2pi^2) int f          p_perp dp_perp dp_z
       Gamma = (1/2pi^2) int v_z f      p_perp dp_perp dp_z   (outward flux, +z)
    """
    pw = p_perp * w_perp                                   # (Npp,)
    base = f * w_pz[None, :, None] * pw[None, None, :]      # (Nz,Npz,Npp)
    inv = 1.0 / (2.0 * np.pi**2)
    n = base.sum(axis=(1, 2)) * inv
    g = (base * vz[None, :, :]).sum(axis=(1, 2)) * inv
    return n, g


def slice_rows(z, zlist):
    seen, out = set(), []
    for zt in zlist:
        j = int(np.argmin(np.abs(z - zt)))
        if j not in seen:
            seen.add(j)
            out.append(j)
    return out


def analyze(fn):
    d = np.load(fn)
    z, p, pp = d['z'], d['p'], d['p_perp']
    Phi, E_static = d['Phi'], d['E_static']
    T, epsF = float(d['T']), float(d['eps_F'])
    w_z, w_pz, w_perp = trap_w(z), trap_w(p), trap_w(pp)
    vz = p[:, None] / np.sqrt(p[:, None]**2 + pp[None, :]**2 + 1.0)  # (Npz,Npp)

    tgt = PV_TARGET.get(round(T, 1))
    tgt_s = f"   [PV24 factor: x{tgt:.0f}]" if tgt else "   [PV24: no quoted factor]"

    print(f"\n================ {fn} ================")
    print(f"   T = {T:g} m_e,  eps_F = {epsF:.3f} m_e,  "
          f"Nz={z.size}, Np={p.size}, Npp={pp.size}, zmax={z[-1]:.0f}")

    # ---- 1. field-energy history: the inflation tracker -----------------
    print("\n--- FIELD ENERGY HISTORY  (electrostatic-energy inflation) ---")
    Es, ts = d['E_snapshots'], d['t']
    E_final = E_static
    infl = float('nan')
    if Es.size and Es.ndim == 2:
        ints = (Es**2 * w_z[None, :]).sum(axis=1)
        i0 = ints[0] if ints[0] else 1.0
        print(f"   {'t':>6} {'intE2dz':>11} {'ratio':>8} {'peak|E|':>9} {'z_overcrit':>11}")
        for k in range(Es.shape[0]):
            m = np.abs(Es[k]) > 1.0
            oc = z[m].max() if m.any() else 0.0
            print(f"   {ts[k]:6.2f} {ints[k]:11.4f} {ints[k]/i0:8.3f} "
                  f"{np.abs(Es[k]).max():9.3f} {oc:11.3f}")
        infl = ints[-1] / i0
        print(f"   --> inflation factor (last/first) = {infl:.3f}{tgt_s}")
        E_final = Es[-1]
    else:
        print("   (no field snapshots saved)")

    # ---- 2. where the field grew ----------------------------------------
    print("\n--- FINAL FIELD PROFILE vs STATIC  (E / E_c) ---")
    print(f"   {'z':>7} {'E_static':>10} {'E_final':>10} {'ratio':>8}")
    for j in slice_rows(z, [0, 1, 2, 5, 10, 15, 20, 30, z[-1] * 0.5, z[-1]]):
        es, ef = E_static[j], E_final[j]
        r = ef / es if abs(es) > 1e-9 else float('nan')
        print(f"   {z[j]:7.2f} {es:10.3f} {ef:10.3f} {r:8.2f}")

    # ---- 3. electron evaporation signature ------------------------------
    print("\n--- ELECTRON EVAPORATION SIGNATURE  (deviation F_- - F_-^(0)) ---")
    Fm = d['Fm_snapshots']
    n_dev = None
    if Fm.size:
        dev = Fm[-1] if Fm.ndim == 4 else Fm
        n_dev, g_dev = moments(dev, vz, w_pz, pp, w_perp)
        eps3 = np.sqrt(p[None, :, None]**2 + pp[None, None, :]**2 + 1.0)
        H = eps3 - Phi[:, None, None]                  # (Nz,Npz,Npp)
        sb = H >= 1.0                                  # can escape to infinity
        n_sb, g_sb = moments(np.where(sb, dev, 0.0), vz, w_pz, pp, w_perp)
        tot = (n_dev * w_z).sum()
        tot_sb = (n_sb * w_z).sum()
        ne0 = (d['ne_static'] * w_z).sum() if 'ne_static' in d else float('nan')
        print(f"   net electron-number change in box : {tot:+.4e}"
              + (f"  ({100*tot/ne0:+.2f}% of static sea)" if ne0 == ne0 else ""))
        print(f"      in supra-barrier states (H>=1) : {tot_sb:+.4e}")
        print(f"   (evaporation -> supra-barrier depletes, net outward current > 0,")
        print(f"    electrons re-accumulate at large z as the extended cloud)")
        print(f"\n   {'z':>7} {'dn_e':>12} {'Gamma_e(out)':>14} {'dn_suprabar':>13}")
        for j in slice_rows(z, [0, 0.5, 1, 2, 4, 7, 10, 15, 20, z[-1]]):
            print(f"   {z[j]:7.2f} {n_dev[j]:+12.3e} {g_dev[j]:+14.3e} {n_sb[j]:+13.3e}")
    else:
        print("   (no electron snapshot saved)")

    # ---- 4. positron outflow --------------------------------------------
    print("\n--- POSITRON OUTFLOW ---")
    Fp = d['Fp_snapshots']
    n_pos = None
    if Fp.size:
        fpos = Fp[-1] if Fp.ndim == 4 else Fp
        n_pos, g_pos = moments(fpos, vz, w_pz, pp, w_perp)
        print(f"   total positrons in box : {(n_pos*w_z).sum():.4e}")
        print(f"   {'z':>7} {'n_pos':>12} {'Gamma_pos(out)':>16}")
        for j in slice_rows(z, [0, 1, 2, 5, 10, 15, 20, z[-1]]):
            print(f"   {z[j]:7.2f} {n_pos[j]:12.3e} {g_pos[j]:+16.3e}")
    else:
        print("   (no positron snapshot saved)")

    # ---- 5. zmax boundary check -----------------------------------------
    print("\n--- zmax BOUNDARY CHECK  (pile-up artifact?) ---")
    hdr = f"   {'z':>8} {'E_final':>10}"
    if n_dev is not None:
        hdr += f" {'dn_e':>12}"
    if n_pos is not None:
        hdr += f" {'n_pos':>12}"
    print(hdr)
    for j in range(max(0, z.size - 6), z.size):
        line = f"   {z[j]:8.3f} {E_final[j]:10.3f}"
        if n_dev is not None:
            line += f" {n_dev[j]:+12.3e}"
        if n_pos is not None:
            line += f" {n_pos[j]:12.3e}"
        print(line)
    return infl


def main():
    if len(sys.argv) < 2:
        print("usage: evap_diag.py FILE.npz [FILE2.npz ...]")
        sys.exit(1)
    results = {}
    for fn in sys.argv[1:]:
        try:
            results[fn] = analyze(fn)
        except Exception as e:
            print(f"\nError in {fn}: {e}")
    if len(results) > 1:
        print("\n\n==================== COMPARISON ====================")
        print(f"   {'file':<28} {'inflation factor':>18}")
        for fn, v in results.items():
            print(f"   {fn:<28} {v:18.3f}")
        print("   (symmetric IC ~ 1.0;  one-way outflow should rise toward PV24)")
    print()


if __name__ == '__main__':
    main()