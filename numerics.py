from __future__ import annotations
import numpy as np
import math

try:
    import cupy as cp
except ImportError:
    cp = None

# =============================================================================
# Full-distribution formulation (Prakapenia & Vereshchagin 2024).
#
# The full electron distribution F_minus = F_-^(0) + dev is evolved, so that the
# unbound (H>0) tail of the Fermi sea can stream outward and inflate the
# electrosphere.
#
# Boundary conditions (Sec. 6 of the paper):
#   z = 0      : interior thermal bath.  Incoming characteristics (v_z>0 feet
#                landing at z<0) carry the equilibrium distribution F_-^(0)(0).
#   z = z_max  : free outflow.  Nothing is injected from above (high edge always
#                zero-extends).
#   |p_z|=p_max: zero-extension (the FD tail is approx 0 there for p_max >> mu).
#
# Advecting the full F_minus by the full field E includes the longitudinal
# linear-response term, so no separate term is needed in p_advect.
# =============================================================================

cuda_source = """
#define PI 3.14159265358979323846

extern "C" {

__device__ void solve_spline_y2(double* y, double* y2, double* u, double h, int N) {
    double h_sq = h * h;
    for (int i = 1; i < N - 1; ++i) {
        double p = 0.5 * y2[i - 1] + 2.0;
        y2[i] = -0.5 / p;
        double rhs = (y[i + 1] - 2.0 * y[i] + y[i - 1]) / h_sq;
        u[i] = (3.0 * rhs - 0.5 * u[i - 1]) / p;
    }
    for (int k = N - 2; k > 0; --k) {
        y2[k] = y2[k] * y2[k + 1] + u[k];
    }
}

// Cubic-spline evaluation with boundary control.
//   t < 0          -> lo_val   (bath inflow from the interior, or 0)
//   t > h*(N-1)    -> 0        (free outflow at the far edge)
__device__ double spline_eval_bc(double* y, double* y2, double h, double t, int N, double lo_val) {
    if (t <= 0.0) return (t == 0.0) ? y[0] : lo_val;
    if (t >= h * (N - 1)) return (t == h * (N - 1)) ? y[N - 1] : 0.0;

    double s = t / h;
    int k = (int)s;
    double a = (k + 1) - s;
    double b = s - k;
    double h_sq = h * h;
    return a * y[k] + b * y[k + 1] + ((a * a * a - a) * y2[k] + (b * b * b - b) * y2[k + 1]) * h_sq / 6.0;
}

__device__ void shift_array_bc(double* y, double* y2, double* u, double* out,
                               double h, double d, int N, double lo_val) {
    for (int i = 0; i < N; ++i) {
        y2[i] = 0.0;
        u[i] = 0.0;
    }
    solve_spline_y2(y, y2, u, h, N);
    for (int i = 0; i < N; ++i) {
        double t = h * i - d;
        out[i] = spline_eval_bc(y, y2, h, t, N, lo_val);
    }
}

// z-advection in two passes so the evaluator can read a DIFFERENT momentum row
// (needed for specular reflection at z=0).
//
// Pass 1 (z_build_kernel): load every (j,k) z-column into y_ws and compute its
// natural-cubic-spline second derivatives y2_ws.
//
// Pass 2 (z_eval_kernel): shift each column by v_z*dt/2 and write F_out, with
// boundary handling:
//   z = 0,  specular=1 (electrons): a foot at z<0 means the electron reflected
//            off the surface, so read the OPPOSITE-momentum row (Np-1-j, which
//            is -p_z on the symmetric grid) evaluated at -foot.  This conserves
//            particle number and recycles the ballistic population -- the effect
//            that inflates the electrosphere.
//   z = 0,  specular=0 (positrons): foot<0 -> 0 (absorbed by the star).
//   z = z_max (always): foot>z_max -> 0 (free outflow).
__global__ void z_build_kernel(
    const double* F, double dz,
    double* y_ws, double* y2_ws, double* u_ws,
    int Nz, int Np, int Np_perp)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;

    if (j < Np && k < Np_perp) {
        int offset = (j * Np_perp + k) * Nz;
        double* y = y_ws + offset;
        double* y2 = y2_ws + offset;
        double* u = u_ws + offset;

        for (int i = 0; i < Nz; ++i) {
            y[i] = F[(i * Np + j) * Np_perp + k];
            y2[i] = 0.0;
            u[i] = 0.0;
        }
        solve_spline_y2(y, y2, u, dz, Nz);
    }
}

// bc_mode at z=0 for a foot landing at z<0 (came from the interior):
//   0 = absorb  : val = 0            (positrons fall into the star)
//   1 = specular: read the -p_z row  (reflecting wall; PRESERVES the symmetric
//                 equilibrium exactly -> NO evaporation, NO inflation)
//   2 = bath    : inject f0_bath[j,k] = f^(0)(z=0, p_z, p_perp) (interior
//                 reservoir; supplies the evaporating high-energy tail that
//                 inflates the electrosphere -- the paper's mechanism)
__global__ void z_eval_kernel(
    double* F_out, const double* v_z, double dz, double dt,
    const double* y_ws, const double* y2_ws, const double* f0_bath,
    int bc_mode, int Nz, int Np, int Np_perp)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;

    if (j < Np && k < Np_perp) {
        // full v_z = p_z / sqrt(p_z^2 + p_perp^2 + 1): now depends on p_perp too,
        // so each (j,k) cell streams at its own correct speed (paper Eq. 19).
        double shift = v_z[j * Np_perp + k] * 0.5 * dt;
        double zmax = dz * (Nz - 1);

        int off = (j * Np_perp + k) * Nz;
        const double* y  = y_ws + off;
        const double* y2 = y2_ws + off;

        int moff = ((Np - 1 - j) * Np_perp + k) * Nz;   // -p_z row (specular)
        const double* my  = y_ws + moff;
        const double* my2 = y2_ws + moff;

        for (int i = 0; i < Nz; ++i) {
            double t = dz * i - shift;
            double val;
            if (t < 0.0) {
                if (bc_mode == 2)      val = f0_bath[j * Np_perp + k];
                else if (bc_mode == 1) val = spline_eval_bc((double*)my, (double*)my2, dz, -t, Nz, 0.0);
                else                   val = 0.0;
            } else if (t > zmax) {
                val = 0.0;
            } else {
                val = spline_eval_bc((double*)y, (double*)y2, dz, t, Nz, 0.0);
            }
            F_out[(i * Np + j) * Np_perp + k] = val;
        }
    }
}

// p_z-advection by sign*E*dt.  sign=+1 for positrons (dp_z/dt=+E),
// sign=-1 for electrons (dp_z/dt=-E).  No linear-response term: the full
// distribution carries its own response.  Zero-extension at |p_z|=p_max.
__global__ void p_advect_kernel(
    const double* F, double* F_out, const double* E,
    double dp, double sign, double dt,
    double* y_ws, double* y2_ws, double* u_ws, double* out_ws,
    int Nz, int Np, int Np_perp)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < Nz && k < Np_perp) {
        double E_local = E[i];
        double shift = sign * E_local * dt;

        int offset = (i * Np_perp + k) * Np;
        double* y = y_ws + offset;
        double* y2 = y2_ws + offset;
        double* u = u_ws + offset;
        double* out = out_ws + offset;

        for (int j = 0; j < Np; ++j) {
            y[j] = F[(i * Np + j) * Np_perp + k];
        }

        shift_array_bc(y, y2, u, out, dp, shift, Np, 0.0);

        for (int j = 0; j < Np; ++j) {
            F_out[(i * Np + j) * Np_perp + k] = out[j];
        }
    }
}

// Schwinger source with Pauli blocking using the full distributions.
//   block = 1 - F_+ - F_-   (F_- is the full electron occupation now)
__global__ void apply_source_kernel(
    double* F_plus, double* F_minus,
    const double* E, double dt, const double* p_perp_grid, const double* g_pz,
    double T, int Nz, int Np, int Np_perp)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < Nz && j < Np && k < Np_perp) {
        double E_local = E[i];
        double absE = fabs(E_local);
        if (absE <= 1e-12) return;

        double pt = p_perp_grid[k];
        double argx = -PI * (pt * pt + 1.0) / absE;
        double log_term = log(-expm1(argx));
        double rate_3D = absE * fabs(log_term);

        int idx = (i * Np + j) * Np_perp + k;
        double fp = F_plus[idx];
        double fm = F_minus[idx];

        if (fp < 0.0) fp = 0.0; else if (fp > 1.0) fp = 1.0;
        if (fm < 0.0) fm = 0.0; else if (fm > 1.0) fm = 1.0;

        double block = 1.0 - fp - fm;
        if (block < 0.0) block = 0.0;

        double inc = rate_3D * block * g_pz[j] * dt;
        F_plus[idx]  += inc;
        F_minus[idx] += inc;
    }
}

}
"""

if cp is not None:
    _module = cp.RawModule(code=cuda_source)
    _z_build_kernel = _module.get_function("z_build_kernel")
    _z_eval_kernel = _module.get_function("z_eval_kernel")
    _p_advect_kernel = _module.get_function("p_advect_kernel")
    _apply_source_kernel = _module.get_function("apply_source_kernel")
else:
    _z_build_kernel = None
    _z_eval_kernel = None
    _p_advect_kernel = None
    _apply_source_kernel = None


def z_advect_cupy(F, F_out, v_z, dz, dt, bc_mode, f0_bath, y_ws, y2_ws, u_ws, out_ws):
    """z-advection by v_z*dt/2 (two-pass).  z=0 boundary set by bc_mode:
        0 = absorb   (positrons fall into the star)
        1 = specular (reflecting wall; preserves symmetric equilibrium -> no inflation)
        2 = bath     (interior reservoir injects f^(0)(0); drives evaporation/inflation)
    f0_bath is the (Np,Np_perp) equilibrium slice f^(0)(z=0,p_z,p_perp).
    `out_ws` is unused now (kept for call-site compatibility)."""
    Nz, Np, Np_perp = F.shape
    block = (16, 16)
    grid = ((Np + 15) // 16, (Np_perp + 15) // 16)
    _z_build_kernel(grid, block, (
        F, dz, y_ws, y2_ws, u_ws, Nz, Np, Np_perp
    ))
    _z_eval_kernel(grid, block, (
        F_out, v_z, dz, dt, y_ws, y2_ws, f0_bath,
        int(bc_mode), Nz, Np, Np_perp
    ))


def p_advect_cupy(F, F_out, E, dp, sign, dt, y_ws, y2_ws, u_ws, out_ws):
    """p_z-advection by sign*E*dt. No linear-response term (full distribution)."""
    Nz, Np, Np_perp = F.shape
    block = (16, 16)
    grid = ((Nz + 15) // 16, (Np_perp + 15) // 16)
    _p_advect_kernel(grid, block, (
        F, F_out, E, dp, sign, dt,
        y_ws, y2_ws, u_ws, out_ws, Nz, Np, Np_perp
    ))


#def apply_source_cupy(F_plus, F_minus, E, dt, p_perp_grid, g_pz, T):
 #   """Schwinger source + Pauli blocking on the full distributions."""
  #  Nz, Np, Np_perp = F_plus.shape
   # block = (8, 8, 8)
    #grid = ((Nz + 7) // 8, (Np + 7) // 8, (Np_perp + 7) // 8)
    #apply_source_kernel(grid, block, (
      #  F_plus, F_minus, E, dt, p_perp_grid, g_pz, float(T),
        #Nz, Np, Np_perp
    #))

def apply_source_cupy(F_plus, F_minus, E, dt, p_perp_grid, g_pz, T, boost=1.0):
    """Schwinger source + Pauli blocking on the full distributions.

    boost: diagnostic multiplier on the pair-creation rate (default 1.0 = physical,
    reproduces the original source EXACTLY).  The source is sub-stepped boost-fold
    within the step, so the Pauli block (1 - f_+ - f_-) is re-evaluated between
    sub-steps and never overshoots, no matter how large boost is.  Used to test
    whether a higher pair rate, such as the one reported by Prakapenia and
    Vereshchagin (2024), drives the field inflation with the spline scheme."""
    Nz, Np, Np_perp = F_plus.shape
    block = (8, 8, 8)
    grid = ((Nz + 7) // 8, (Np + 7) // 8, (Np_perp + 7) // 8)
    n_sub = max(1, math.ceil(boost))
    dt_sub = dt * boost / n_sub
    for _ in range(n_sub):
        _apply_source_kernel(grid, block, (
            F_plus, F_minus, E, dt_sub, p_perp_grid, g_pz, float(T),
            Nz, Np, Np_perp
        ))

def compute_current_cupy(F_plus, F_minus, F_minus_static, v_z, w_pz, w_perp, p_perp_grid):
    """j_z(z) = (1/2pi^2) integral v_z (F_+ - dev) d^3p,  dev = F_- - F_-^(0).

    v_z is now the FULL 2-D velocity v_z(p_z, p_perp) = p_z/sqrt(p_z^2+p_perp^2+1),
    so the Ampere current uses the same physical velocity as the z-advection.

    Adding F_minus_static back means the *static* Fermi sea contributes its
    analytic value (exactly zero, since F_-^(0) is even in p_z). Computing it on
    the same grid cancels the small odd/even discretization artifact that would
    otherwise kick the field at t=0."""
    dF = F_plus - F_minus + F_minus_static
    vw = v_z * w_pz[:, None]                  # (Np, Np_perp): velocity x p_z weight
    p_w = p_perp_grid * w_perp                # (Np_perp,): transverse measure
    integrand = dF * vw[None, :, :] * p_w[None, None, :]
    return cp.sum(integrand, axis=(1, 2)) / (2.0 * cp.pi**2)


def source_induced_current_cupy(E, F_plus, F_minus, p_perp_grid, w_perp, j0=None):
    """Source-induced (Schwinger displacement) current.

    Second term on the right-hand side of dE/dt in Prakapenia & Vereshchagin
    2024 eq 19.  Same logarithmic factor and Pauli blocking as the source
    kernel, evaluated at p_z = 0 via the delta function, multiplied by
    sign(E).  Missing from the original kinetic-current-only Ampere update.

    NOTE.  Its sign in dE/dt is opposite to inflation (the ln factor is
    negative).  It is included for fidelity to the paper, not as a
    field-inflation driver.  The actual rate gap may need other diagnostics
    in addition; see notes."""
    absE = cp.abs(E)
    absE_safe = cp.where(absE > 1e-12, absE, 1.0)

    pt = p_perp_grid
    argx = -cp.pi * (pt**2 + 1.0)[None, :] / absE_safe[:, None]
    log_term = cp.log(-cp.expm1(argx))
    # eq.19 weights the log-factor by the PAIR ENERGY p0 = sqrt(p_perp^2 + 1)
    # at p_|| = 0 (set by the delta function), NOT by |E|.  |E| is the
    # pair-creation-RATE prefactor (used in the source kernel); the
    # displacement current weights the same log-factor by the pair energy.
    energy_perp = cp.sqrt(pt**2 + 1.0)
    rate_z_perp = energy_perp[None, :] * cp.abs(log_term)
    rate_z_perp = cp.where(absE[:, None] > 1e-12, rate_z_perp, 0.0)

    # Pauli factor at p_z = 0.  Use the precomputed nearest-zero index j0
    # (from background.argmin) rather than assuming Np//2 is the zero cell:
    # for an EVEN Np the grid has no exact p_z=0 point and Np//2 lands at
    # +dp/2, slightly off the Fermi edge.  If j0 is not supplied, fall back
    # to argmin on the perpendicular-independent assumption Np//2.
    if j0 is None:
        j0 = F_plus.shape[1] // 2
    fp0 = cp.clip(F_plus[:, j0, :], 0.0, 1.0)
    fm0 = cp.clip(F_minus[:, j0, :], 0.0, 1.0)
    # clamp the blocking factor non-negative, matching apply_source_kernel
    # and compute_total_rate_cupy (prevents a spurious negative source
    # current if numerical overshoot gives f_+ + f_- > 1).
    block = cp.maximum(0.0, 1.0 - fp0 - fm0)

    integrand = rate_z_perp * block * (pt * w_perp)[None, :]
    j_src = cp.sum(integrand, axis=1) / (2.0 * cp.pi**2)
    return cp.sign(E) * j_src


def ampere_update_cupy(E, F_plus, F_minus, F_minus_static, v_z, w_pz, w_perp, p_perp_grid, dt, j0=None):
    """dE/dt = -4 pi alpha (j_kin + 2 j_src), the full two-current field
    equation of Prakapenia & Vereshchagin eq 19.  j_kin is the conduction
    current (first term); j_src is the source/displacement current (second
    term).  The factor 2 on j_src is the 4-alpha-vs-2-alpha coefficient ratio
    between the second and first terms of eq 19.

    j0 is the nearest-zero p_z index (from background); passing it makes the
    source current evaluate the Pauli factor at the true p_z=0 grid point
    rather than assuming Np//2."""
    j_kin = compute_current_cupy(F_plus, F_minus, F_minus_static,
                                 v_z, w_pz, w_perp, p_perp_grid)
    j_src = source_induced_current_cupy(E, F_plus, F_minus, p_perp_grid, w_perp, j0=j0)
    ALPHA = 1.0 / 137.035999084
    # Full eq.19 dE/dt: conduction current j_kin (first term) + source/
    # displacement current j_src (second term).  The factor 2 is the
    # 4-alpha-vs-2-alpha coefficient ratio between the second and first terms
    # of eq.19 (checked against Prakapenia & Vereshchagin 2024 ApJ and 2026
    # PRD).  j_src screens the field, so it cannot drive inflation.
    E -= 4.0 * cp.pi * ALPHA * (j_kin + 2.0 * j_src) * dt
    return E


def diffuse_cupy(F, nu_z, nu_p):
    F_out = F.copy()
    if nu_z > 0.0:
        lap_z = cp.zeros_like(F)
        lap_z[1:-1, :, :] = F[2:, :, :] - 2.0 * F[1:-1, :, :] + F[:-2, :, :]
        F_out += nu_z * lap_z
    if nu_p > 0.0:
        lap_p = cp.zeros_like(F)
        lap_p[:, 1:-1, :] = F[:, 2:, :] - 2.0 * F[:, 1:-1, :] + F[:, :-2, :]
        F_out += nu_p * lap_p
    return F_out


def compute_total_rate_cupy(F_plus, F_minus, E, w_z, w_pz, w_perp, p_perp_grid, g_pz, T):
    """Total pair-creation rate (natural units). Pauli factor uses the full
    distributions: block = 1 - F_+ - F_-."""
    absE = cp.abs(E)
    absE_safe = cp.where(absE > 1e-12, absE, 1.0)

    pt = p_perp_grid
    argx = -cp.pi * (pt**2 + 1.0)[None, :] / absE_safe[:, None]
    log_term = cp.log(-cp.expm1(argx))

    rate_3D = absE_safe[:, None] * cp.abs(log_term)
    rate_3D = cp.where(absE[:, None] > 1e-12, rate_3D, 0.0)

    fp = cp.clip(F_plus, 0.0, 1.0)
    fm = cp.clip(F_minus, 0.0, 1.0)
    block = cp.maximum(0.0, 1.0 - fp - fm)

    integrand = rate_3D[:, None, :] * block * g_pz[None, :, None] * pt[None, None, :]
    integrand *= w_z[:, None, None] * w_pz[None, :, None] * w_perp[None, None, :]

    return float(cp.sum(integrand) / (2.0 * cp.pi**2))