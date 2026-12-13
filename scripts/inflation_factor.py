#!/usr/bin/env python3
"""
inflation_factor.py -- field energy inflation factor of saved runs (Table 1).

    python scripts/inflation_factor.py data/run_T3_z120.npz data/run_T6_z120.npz \
        data/run_T7_z120.npz data/run_T9_z120.npz

The inflation factor is the electrostatic field energy, the integral of
E^2 dz, at the last snapshot divided by that of the static field. It is
printed over the pair creation region z < 30 and over the full domain. The
full domain value grows with z_max, because the uniform residual field beyond
the positron front fills the outer domain, so the article quotes the z < 30
value. The last column is the change of the surface peak of |E| between the
static field and the last snapshot.

Only numpy is needed, no GPU.
"""
import argparse

import numpy as np


def field_energy(E, z, z_window=None):
    """Integral of E^2 dz, over z <= z_window when it is given."""
    m = np.ones(z.shape, dtype=bool) if z_window is None else z <= z_window
    return float(np.trapezoid(E[m]**2, z[m]))


def main():
    ap = argparse.ArgumentParser(
        description='Field energy inflation factor of saved runs.')
    ap.add_argument('files', nargs='+',
                    help='run files with z, t, T, E_snapshots and E_static')
    ap.add_argument('--zwin', type=float, default=30.0,
                    help='upper end of the window in units of lambda_C (default 30)')
    args = ap.parse_args()

    win_label = f'z < {args.zwin:g}'
    print(f"{'file':<28} {'T':>4} {'z_max':>6} {'t':>6} {win_label:>8} "
          f"{'full':>7} {'peak shift':>11}")
    for fn in args.files:
        d = np.load(fn, allow_pickle=False)
        z, E_st, E_end = d['z'], d['E_static'], d['E_snapshots'][-1]
        win = field_energy(E_end, z, args.zwin) / field_energy(E_st, z, args.zwin)
        full = field_energy(E_end, z) / field_energy(E_st, z)
        shift = np.abs(E_end).max() / np.abs(E_st).max() - 1.0
        print(f"{fn:<28} {float(d['T']):4g} {z[-1]:6g} {float(d['t'][-1]):6.2f} "
              f"{win:8.3f} {full:7.3f} {100 * shift:+10.2f}%")


if __name__ == '__main__':
    main()
