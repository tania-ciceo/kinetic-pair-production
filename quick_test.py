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

print('=== Quick test (small grid, short time) ===\n')

cfg = SimulationConfig(
    Nz=80, Np=120, z_max=8.0, p_max=40.0,
    T=3.0, eps_F=39.139, dt=2e-3,
    N_E=32, E_max=120.0,
)
print('Building simulation...')
t0 = time.time()
sim = Simulation(cfg)
print(f'Build time: {time.time()-t0:.1f} s\n')

print('Running for 2 Compton times...')
t0 = time.time()
sim.run(t_end=2.0, snap_dt=0.2)
print(f'\nRun time: {time.time()-t0:.1f} s')

diagnostics.summary(sim.history, sim.bg.z, sim.bg.p, sim.bg.E_static,
                    Prakapenia_ref=(1.86e55, 7.94e50))
print('\nIf the rate is within a factor of ~10 of Prakapenia, you are on the right track.')
print('(Coarse grid + short time means we expect some deviation.)')
