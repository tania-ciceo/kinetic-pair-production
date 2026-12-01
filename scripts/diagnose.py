"""
Diagnostic script: decompose the pair production rate integral to find
where the 40x discrepancy with Prakapenia lives.

Runs NO GPU simulation — uses only the background and computes the
Prakapenia eq.14 integral analytically so we can see:
  1. The integrand n_dot(z) = (E/2pi^2) * integral_dp_perp ... at each z
  2. The total nat = integral dz n_dot(z)
  3. The expected rate in CGS
  4. Whether the blocking (1-f_e) is the culprit
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from scipy.integrate import quad
from electrosphere.background import build_background, E_of_Phi

PI = np.pi
ALPHA = 1.0 / 137.035999084
M_E_ERG  = 8.1871057769e-7
LAM_C_CM = 3.8615926796e-11
TAU_C_S  = 1.2880886677e-21
ME4_TO_CGS = 1.0 / (TAU_C_S * LAM_C_CM**3)

T      = 3.0
EPS_F  = 18.7 / 0.5109989461   # 36.6 m_e  (our default)
EPS_F_P = 20.0 / 0.5109989461  # 39.1 m_e  (Prakapenia)
R_CM   = 1.0e6
PRE    = 4 * PI * R_CM**2 * LAM_C_CM * ME4_TO_CGS

def f_FD(p_perp, Phi, T):
    eps = np.sqrt(p_perp**2 + 1.0)
    x = (eps - Phi) / T
    if x > 500: return 0.0
    if x < -500: return 1.0
    return 1.0 / (np.exp(x) + 1.0)

def ndot_integrand(p_perp, E, Phi, T):
    """Integrand of Prakapenia eq.14: p_perp * (1-f_e) * |ln(1-exp(-pi(p^2+1)/E))|"""
    if E < 1e-12: return 0.0
    argx = -PI * (p_perp**2 + 1.0) / E
    if argx < -500: log_term = -argx   # |ln| ≈ exp(-argx) for very negative argx — wait
    # actually |ln(1 - exp(argx))| for argx very negative ≈ exp(argx)
    log_term = abs(np.log(1.0 - np.exp(argx)))
    block = 1.0 - f_FD(p_perp, Phi, T)
    return p_perp * block * log_term

def ndot(E, Phi, T, p_max=30.0):
    """n_dot at a single (E, Phi) point. Returns in natural units."""
    if E < 1e-12: return 0.0
    integral, _ = quad(ndot_integrand, 0, p_max, args=(E, Phi, T),
                       limit=200, epsrel=1e-6)
    return (E / (2 * PI**2)) * integral

def run_for_epsF(eps_F, label):
    bg = build_background(T=T, eps_F=eps_F,
                          z_max=12.0, Nz=300,
                          p_max=60.0, Np=400,
                          p_perp_max=8.0, Np_perp=100)
    z   = bg.z
    Phi = bg.Phi
    E   = bg.E_static

    print(f"\n=== {label} (eps_F = {eps_F:.2f} m_e = {eps_F*0.511:.1f} MeV) ===")
    print(f"  Phi_0 = {Phi[0]:.4f} m_e,  E_0/E_c = {E[0]:.4f}")

    # Integrand n_dot(z) at each z cell
    ndot_z = np.zeros(len(z))
    for i in range(len(z)):
        ndot_z[i] = ndot(E[i], Phi[i], T)

    # Print profile at key Phi values
    print(f"\n  z-profile of integrand n_dot(z) [nat units = pairs/(lC^2 tauC)]:")
    print(f"  {'z':>6}  {'Phi':>6}  {'E/Ec':>6}  {'1-f_e(p=0)':>10}  {'n_dot':>12}")
    for i in range(0, len(z), len(z)//20):
        fe0 = f_FD(0.0, Phi[i], T)
        print(f"  {z[i]:6.2f}  {Phi[i]:6.3f}  {E[i]:6.3f}  {1-fe0:10.4f}  {ndot_z[i]:12.4e}")

    # Total nat = integral dz n_dot(z)
    dz = z[1] - z[0]
    nat = np.trapezoid(ndot_z, z)
    rate_cgs = PRE * nat

    print(f"\n  nat = integral dz n_dot(z) = {nat:.4e}")
    print(f"  PRE = {PRE:.4e}")
    print(f"  rate_cgs (initial, Pauli from static only) = {rate_cgs:.4e} s^-1")

    # Also compute WITHOUT Pauli blocking (pure Schwinger)
    def ndot_no_block(E, p_max=30.0):
        if E < 1e-12: return 0.0
        def intgd(p):
            argx = -PI*(p**2+1)/E
            return p * abs(np.log(1-np.exp(argx)))
        I, _ = quad(intgd, 0, p_max, limit=200, epsrel=1e-6)
        return (E/(2*PI**2)) * I

    ndot_z_noblock = np.array([ndot_no_block(E[i]) for i in range(len(z))])
    nat_noblock = np.trapezoid(ndot_z_noblock, z)
    print(f"  rate WITHOUT Pauli blocking = {PRE*nat_noblock:.4e} s^-1  "
          f"(blocking suppression factor = {nat/nat_noblock:.4f})")

    return rate_cgs

if __name__ == '__main__':
    r1 = run_for_epsF(EPS_F,   "Our default (18.7 MeV)")
    r2 = run_for_epsF(EPS_F_P, "Prakapenia  (20.0 MeV)")

    print(f"\n=== Comparison ===")
    print(f"  Our rate    = {r1:.3e} s^-1")
    print(f"  Prakapenia  = {r2:.3e} s^-1")
    print(f"  Ratio       = {r2/r1:.2f}x")
    print(f"  Paper value (T=3, t=17) = 8.0e54 s^-1")
    print(f"  Gap to paper = {8e54/r1:.1f}x  (our)  {8e54/r2:.1f}x  (Prakapenia eps_F)")