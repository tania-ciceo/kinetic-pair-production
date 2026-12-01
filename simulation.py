from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Optional, Callable, List
import numpy as np

from .background import Background, build_background
from . import numerics
from . import numerics_upwind

try:
    import cupy as cp
except ImportError:
    cp = None

M_E_ERG  = 8.1871057769e-7
LAM_C_CM = 3.8615926796e-11
TAU_C_S  = 1.2880886677e-21
M_E_MEV  = 0.5109989461
ME4_TO_CGS = 1.0 / (TAU_C_S * LAM_C_CM**3)

@dataclass
class SimulationConfig:
    Nz:    int   = 100
    Np:    int   = 150
    Np_perp: int = 15
    z_max: float = 20.0          # was 12.0 -- inflated field reaches ~10 lambda_C,
                                 # so the outflow edge must sit well beyond that.
    p_max: float = 60.0
    p_perp_max: float = 8.0
    T:     float = 3.0
    eps_F: float = 18.7 / M_E_MEV
    dt:    float = 2.0e-3
    R_cm:  float = 1.0e6
    sigma_p: float = 0.5
    nu_z:    float = 0.0
    nu_p:    float = 0.0
    clamp:   bool  = True        # clip F_+ , F_- to [0,1] each step (spline guard)
    full_vz: bool  = True        # v_z = p_z/sqrt(p_z^2+p_perp^2+1) (paper Eq.19).
                                 # False -> reduced p_z/sqrt(p_z^2+1).
    bc_z0:   str   = 'bath'      # electron z=0 boundary:
                                 #  'bath'     = interior reservoir injects f^(0)(0);
                                 #               supplies evaporating tail -> inflation
                                 #  'specular' = reflecting wall; preserves symmetric
                                 #               equilibrium exactly -> NO inflation
    seed_outflow: bool = False   # off-equilibrium seed: zero the *incoming* unbound
                                 # electrons (H = eps - Phi(z) >= 1 AND p_z < 0) in the
                                 # INITIAL F_minus only. Displaces the system from the
    source_boost: float = 1.0  # diagnostic: multiply the Schwinger pair-creation rate
    # by this factor (1.0 = physical). Tests whether a higher
    # rate, such as the one reported by Prakapenia and Vereshchagin
    # (2024), drives the field inflation with the spline scheme.
                                 # stationary fixed point so the electrosphere can inflate.
    scheme_z: str = 'spline'     # z-advection: 'spline' (cubic semi-Lagrangian,
                                 # O(dx^4), diffusion-free) or 'upwind' (first-order,
                                 # diffusive -- emulates a low-order scheme).
    scheme_p: str = 'spline'     # p_z-advection: 'spline' or 'upwind'. Prakapenia and
                                 # Vereshchagin (2024) use first-order upwind on dp~4.

@dataclass
class SimulationHistory:
    t:    List[float]   = field(default_factory=list)
    rate: List[float]   = field(default_factory=list)
    peakE: List[float]  = field(default_factory=list)
    E_snapshots: List[np.ndarray] = field(default_factory=list)
    Fp_snapshots: List[np.ndarray] = field(default_factory=list)
    Fm_snapshots: List[np.ndarray] = field(default_factory=list)

class Simulation:
    def __init__(self, cfg: SimulationConfig, verbose: bool = True):
        if cp is None:
            raise ImportError("CuPy is not installed. Simulation requires CuPy to run.")

        self.cfg = cfg
        self.verbose = verbose
        if verbose:
            print(f'Building background (Nz={cfg.Nz}, Np={cfg.Np}, Np_perp={cfg.Np_perp})...')
        t0 = time.time()
        self.bg: Background = build_background(
            T=cfg.T, eps_F=cfg.eps_F,
            z_max=cfg.z_max, Nz=cfg.Nz,
            p_max=cfg.p_max, Np=cfg.Np,
            p_perp_max=cfg.p_perp_max, Np_perp=cfg.Np_perp
        )
        if verbose:
            print(f'  Phi_0 = {self.bg.Phi[0]:.4f}, E_0/E_c = {self.bg.E_static[0]:.4f}')
            print(f'  ... background done in {time.time()-t0:.1f} s')

        Nz, Np, Np_perp = cfg.Nz, cfg.Np, cfg.Np_perp

        # Precompute integration weights and g_pz
        dz = self.bg.z[1] - self.bg.z[0]
        dp_z = self.bg.p[1] - self.bg.p[0]
        dp_perp = self.bg.p_perp[1] - self.bg.p_perp[0] if Np_perp > 1 else 1.0

        sigma_p = max(self.cfg.sigma_p, 2.0 * dp_z)
        inv2s2 = 1.0 / (2.0 * sigma_p * sigma_p)
        g_pz = np.exp(-(self.bg.p**2) * inv2s2)
        g_pz /= np.sum(g_pz) * dp_z

        w_pz = np.ones_like(self.bg.p) * dp_z
        w_pz[0] *= 0.5
        w_pz[-1] *= 0.5

        w_perp = np.ones_like(self.bg.p_perp) * dp_perp
        w_perp[0] *= 0.5
        w_perp[-1] *= 0.5

        w_z = np.ones_like(self.bg.z) * dz
        w_z[0] *= 0.5
        w_z[-1] *= 0.5

        # ---- Device state ----
        # F_minus is now the FULL electron distribution, initialised to the
        # static Fermi sea.  F_plus (positrons) starts empty.
        self.d_F_plus  = cp.zeros((Nz, Np, Np_perp), dtype=cp.float64)
        self.d_F_minus = cp.asarray(self.bg.F_minus_static).copy()
        self.d_F_tmp   = cp.zeros((Nz, Np, Np_perp), dtype=cp.float64)
        self.d_E       = cp.asarray(self.bg.E_static).copy()

        # Off-equilibrium seed (cfg.seed_outflow): remove the *incoming* unbound
        # electrons from the INITIAL distribution only.  The symmetric f^(0)
        # unphysically includes electrons with enough energy to escape (H>=1) yet
        # moving inward (p_z<0) -- they could only have come "from infinity."
        # Zeroing them leaves the escaping tail as a one-way outflow, displacing
        # the system from the exact stationary fixed point.  F_minus_static (the
        # Ampere reference and bath-inflow value) is deliberately left symmetric,
        # so this deficit appears at t=0 as a net current that kicks the field
        # outward and lets the overcritical region inflate.
        if cfg.seed_outflow:
            _eps  = np.sqrt(self.bg.p[None, :, None]**2
                            + self.bg.p_perp[None, None, :]**2 + 1.0)   # (1,Np,Np_perp)
            _H    = _eps - self.bg.Phi[:, None, None]                   # (Nz,Np,Np_perp)
            _mask = (_H >= 1.0) & (self.bg.p[None, :, None] < 0.0)
            _f = cp.asnumpy(self.d_F_minus)
            _f[np.broadcast_to(_mask, _f.shape)] = 0.0
            self.d_F_minus = cp.asarray(np.ascontiguousarray(_f))
            if verbose:
                _n = float(_mask.sum())
                print(f'  seed_outflow ON: zeroed incoming-unbound electrons '
                      f'({100.0*_n/_mask.size:.1f}% of phase-space cells)')

        # Static sea kept around only for: (a) the Ampere current-artifact
        # cancellation, (b) the z=0 thermal-bath inflow value.
        self.d_F_minus_static = cp.asarray(self.bg.F_minus_static)
        self.d_E_static       = cp.asarray(self.bg.E_static)
        # full v_z(p_z,p_perp) = p_z / sqrt(p_z^2 + p_perp^2 + 1) as a 2-D
        # (Np, Np_perp) array, used by BOTH the z-advection and the Ampere
        # current. This is the form in Prakapenia & Vereshchagin (2024, Eq.19);
        # the old reduced form p_z/sqrt(p_z^2+1) overestimates the streaming
        # speed of the high-p_perp background electrons that drive the inflation.
        # cfg.full_vz=False reverts to the reduced form for comparison.
        _p  = self.bg.p
        _pp = self.bg.p_perp
        if cfg.full_vz:
            _vz2d = _p[:, None] / np.sqrt(_p[:, None]**2 + _pp[None, :]**2 + 1.0)
        else:
            _vz2d = (_p / np.sqrt(_p**2 + 1.0))[:, None] * np.ones((1, Np_perp))
        self.d_v_z            = cp.asarray(np.ascontiguousarray(_vz2d, dtype=np.float64))
        # interior thermal-bath inflow: the equilibrium slice f^(0)(z=0, p_z, p_perp).
        # Injected for outgoing electron characteristics whose foot lands at z<0.
        self.d_f0_bath = cp.asarray(
            np.ascontiguousarray(self.bg.F_minus_static[0, :, :], dtype=np.float64))
        # electron z=0 boundary mode: 2=bath (default), 1=specular
        self.bc_mode_e = 2 if getattr(cfg, 'bc_z0', 'bath') == 'bath' else 1
        self.d_p_perp         = cp.asarray(self.bg.p_perp)
        self.d_g_pz           = cp.asarray(g_pz)
        self.d_w_pz           = cp.asarray(w_pz)
        self.d_w_perp         = cp.asarray(w_perp)
        self.d_w_z            = cp.asarray(w_z)

        # Specular reflection at z=0 handles the interior boundary now; no bath
        # arrays needed.  Electrons reflect (specular=True), positrons are
        # absorbed (specular=False).

        # Spline workspaces
        self.d_z_y   = cp.empty((Np, Np_perp, Nz), dtype=cp.float64)
        self.d_z_y2  = cp.empty((Np, Np_perp, Nz), dtype=cp.float64)
        self.d_z_u   = cp.empty((Np, Np_perp, Nz), dtype=cp.float64)
        self.d_z_out = cp.empty((Np, Np_perp, Nz), dtype=cp.float64)

        self.d_p_y   = cp.empty((Nz, Np_perp, Np), dtype=cp.float64)
        self.d_p_y2  = cp.empty((Nz, Np_perp, Np), dtype=cp.float64)
        self.d_p_u   = cp.empty((Nz, Np_perp, Np), dtype=cp.float64)
        self.d_p_out = cp.empty((Nz, Np_perp, Np), dtype=cp.float64)

        self.t = 0.0
        self.collision_op: Optional[Callable] = None
        self.screening_factor: Optional[Callable] = None
        self.history = SimulationHistory()
        self.PRE = (4.0 * np.pi * cfg.R_cm**2 * LAM_C_CM * ME4_TO_CGS)

    def rate_cgs(self) -> float:
        nat = numerics.compute_total_rate_cupy(
            self.d_F_plus, self.d_F_minus,
            self.d_E, self.d_w_z, self.d_w_pz, self.d_w_perp,
            self.d_p_perp, self.d_g_pz, self.cfg.T
        )
        return self.PRE * nat

    def peak_E(self) -> float:
        return float(cp.max(cp.abs(self.d_E)))

    def _zadv(self, F, bc_mode):
        """z-advection (half step), dispatched by cfg.scheme_z.
        spline -> cubic semi-Lagrangian (diffusion-free, original).
        upwind -> first-order upwind (diffusive)."""
        dz = self.bg.z[1] - self.bg.z[0]
        if getattr(self.cfg, 'scheme_z', 'spline') == 'upwind':
            return numerics_upwind.z_advect_upwind(F, self.d_v_z, dz, self.cfg.dt,
                                                   bc_mode, self.d_f0_bath, xp=cp)
        numerics.z_advect_cupy(F, self.d_F_tmp, self.d_v_z, dz, self.cfg.dt, bc_mode,
                               self.d_f0_bath, self.d_z_y, self.d_z_y2,
                               self.d_z_u, self.d_z_out)
        out = self.d_F_tmp
        self.d_F_tmp = F
        return out

    def _padv(self, F, sign):
        """p_z-advection (full step), dispatched by cfg.scheme_p.
        sign = +1 positrons (dp_z/dt = +E), -1 electrons (dp_z/dt = -E)."""
        dp = self.bg.p[1] - self.bg.p[0]
        if getattr(self.cfg, 'scheme_p', 'spline') == 'upwind':
            return numerics_upwind.p_advect_upwind(F, self.d_E, dp, sign,
                                                   self.cfg.dt, xp=cp)
        numerics.p_advect_cupy(F, self.d_F_tmp, self.d_E, dp, sign, self.cfg.dt,
                               self.d_p_y, self.d_p_y2, self.d_p_u, self.d_p_out)
        out = self.d_F_tmp
        self.d_F_tmp = F
        return out

    def step(self):
        dt = self.cfg.dt

        # 1. z-shift (half) -- electrons: interior bath/specular; positrons absorbed
        self.d_F_plus  = self._zadv(self.d_F_plus, 0)
        self.d_F_minus = self._zadv(self.d_F_minus, self.bc_mode_e)

        # 2. Ampere (static sea added back to cancel the grid current artifact)
        # pass bg.j0 (true nearest-zero p_z index) so the source current
        # evaluates the Pauli factor at the real p_z=0 grid point.
        self.d_E = numerics.ampere_update_cupy(
            self.d_E, self.d_F_plus, self.d_F_minus, self.d_F_minus_static,
            self.d_v_z, self.d_w_pz, self.d_w_perp, self.d_p_perp, dt,
            j0=int(self.bg.j0))

        # 3. p-shift (full distributions, no linear-response term)
        self.d_F_plus  = self._padv(self.d_F_plus, +1.0)
        self.d_F_minus = self._padv(self.d_F_minus, -1.0)

        # 4. Source
        numerics.apply_source_cupy(self.d_F_plus, self.d_F_minus,
                                   self.d_E, dt, self.d_p_perp, self.d_g_pz, self.cfg.T,
                                   self.cfg.source_boost)

        # 5. z-shift (half)
        self.d_F_plus  = self._zadv(self.d_F_plus, 0)
        self.d_F_minus = self._zadv(self.d_F_minus, self.bc_mode_e)

        # 6. Diffuse (default off) -- explicit Laplacian, independent of the scheme
        if self.cfg.nu_z != 0.0 or self.cfg.nu_p != 0.0:
            self.d_F_plus  = numerics.diffuse_cupy(self.d_F_plus,  self.cfg.nu_z, self.cfg.nu_p)
            self.d_F_minus = numerics.diffuse_cupy(self.d_F_minus, self.cfg.nu_z, self.cfg.nu_p)

        # 7. Occupation-number guard: f must stay in [0,1].  Trims cubic-spline
        #    overshoot at the sharp Fermi surface.  Set cfg.clamp=False to study
        #    strict conservation instead.
        if self.cfg.clamp:
            cp.clip(self.d_F_plus,  0.0, 1.0, out=self.d_F_plus)
            cp.clip(self.d_F_minus, 0.0, 1.0, out=self.d_F_minus)

        if self.collision_op is not None:
            self.collision_op(self, dt)

        self.t += dt

    def run(self, t_end: float, snap_dt: float = -1.0, keep_snapshots: bool = True, verbose: bool = True) -> SimulationHistory:
        if snap_dt <= 0.0:
            snap_dt = t_end / 40.0
        t_next = self.t
        n_steps = 0
        last_print = time.time()
        self._record(keep_snapshots)

        while self.t < t_end - 1e-12:
            self.step()
            n_steps += 1
            if self.t >= t_next + snap_dt:
                self._record(keep_snapshots)
                t_next = self.t
                if verbose and time.time() - last_print > 2.0:
                    print(f'  t = {self.t:.3f}/{t_end:.3f},  '
                          f'rate = {self.history.rate[-1]:.3e} s^-1,  '
                          f'peakE/E_c = {self.history.peakE[-1]:.2f}')
                    last_print = time.time()

        if self.t > self.history.t[-1]:
            self._record(keep_snapshots)
        if verbose:
            print(f'  done.  {n_steps} steps,  t = {self.t:.3f}')
        return self.history

    def _record(self, keep_snapshots: bool):
        self.history.t.append(self.t)
        self.history.rate.append(self.rate_cgs())
        self.history.peakE.append(self.peak_E())
        if keep_snapshots:
            self.history.E_snapshots.append(cp.asnumpy(self.d_E))
            self.history.Fp_snapshots.append(cp.asnumpy(self.d_F_plus))
            # store the dynamical electron deviation so existing diagnostics that
            # expect "what changed" still work, and snapshots stay small-valued
            self.history.Fm_snapshots.append(cp.asnumpy(self.d_F_minus - self.d_F_minus_static))

    def save_npz(self, path: str):
        hist = self.history
        np.savez_compressed(
            path,
            t=np.array(hist.t),
            rate=np.array(hist.rate),
            peakE=np.array(hist.peakE),
            E_snapshots=np.array(hist.E_snapshots) if hist.E_snapshots else np.empty(0),
            Fp_snapshots=np.array(hist.Fp_snapshots) if hist.Fp_snapshots else np.empty(0),
            Fm_snapshots=np.array(hist.Fm_snapshots) if hist.Fm_snapshots else np.empty(0),
            z=self.bg.z, p=self.bg.p, p_perp=self.bg.p_perp,
            E_static=self.bg.E_static, Phi=self.bg.Phi,
            ne_static=self.bg.n_e_static,
            T=self.cfg.T, eps_F=self.cfg.eps_F,
        )
        if self.verbose:
            print(f'Saved to {path}')