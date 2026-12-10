"""
Quick smoke test: runs the full pipeline on a small grid in ~1-2 minutes.
Useful to verify the install works before launching production runs.

Usage:  python scripts/quick_test.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from electrosphere import Simulation, SimulationConfig, diagnostics

print('quick test, small grid and short run\n')

cfg = SimulationConfig(
    Nz=80, Np=120, z_max=8.0, p_max=40.0,
    T=3.0, eps_F=39.139, dt=2e-3,
)
print('building the simulation')
t0 = time.time()
sim = Simulation(cfg)
print(f'build time = {time.time()-t0:.1f} s\n')

print('running for 2 Compton times')
t0 = time.time()
sim.run(t_end=2.0, snap_dt=0.2)
print(f'\nrun time = {time.time()-t0:.1f} s')

diagnostics.summary(sim.history, sim.bg.z, sim.bg.p, sim.bg.p_perp, sim.bg.E_static)
print('\nquick test finished, the rate on this coarse grid is not converged')
