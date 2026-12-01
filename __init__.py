"""
Relativistic Vlasov-Ampere solver for the electrosphere of a bare strange
star, with Schwinger pair creation and Pauli blocking. The kernels run on
NVIDIA GPUs through CuPy.

Quick start:

    from electrosphere import Simulation, SimulationConfig

    cfg = SimulationConfig(T=3.0, eps_F=18.7/0.5109989461,
                           Nz=200, Np=300, dt=2e-3)
    sim = Simulation(cfg)
    sim.run(t_end=4.0, snap_dt=0.2)

    from electrosphere import diagnostics
    diagnostics.summary(sim.history, sim.bg.z, sim.bg.p, sim.bg.p_perp, sim.bg.E_static,
                        Prakapenia_ref=(1.86e55, 7.94e50))
    diagnostics.make_plots(sim.history, sim.bg.z, sim.bg.p, sim.bg.p_perp, sim.bg.E_static,
                           outdir='./plots', T=3.0)

Production runs: see scripts/run_production.py
"""
from .simulation import Simulation, SimulationConfig, SimulationHistory
from .background import Background, build_background
from . import diagnostics
from . import numerics
from . import source

__version__ = '0.1.0'
__all__ = ['Simulation', 'SimulationConfig', 'SimulationHistory',
           'Background', 'build_background',
           'diagnostics', 'numerics', 'source']
