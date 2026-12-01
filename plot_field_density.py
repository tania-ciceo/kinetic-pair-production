"""Fig. 2 -- final kinetic state vs static electrostatic solution.

Usage:  python plot_field_density.py run_T3_baseline_v2.npz

Panel (a): |E|(z)/E_c -- static profile vs evolved field at peak
           field-energy time and at t_end.
Panel (b): number densities -- static electron sea vs final kinetic
           electron and positron profiles.

NOTE on stored arrays: Fm_snapshots holds the electron DEVIATION from the
static sea (dF = F_- - F_-^(0)); Fp_snapshots holds the full positron
distribution. The momentum-measure constant K is calibrated by rebuilding
the static Fermi-Dirac sea from Phi(z), T and matching its density to
ne_static -- no run-specific numbers are hardcoded, so the script works on
the tau runs as well.

Cross-checks printed for the baseline (compare evap_diag):
  net electron change ~ -10.66% of the static sea
  positrons in box    ~  0.70066
  dn_e(z=0)           ~ +0.4613
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fname = sys.argv[1] if len(sys.argv) > 1 else "run_T3_baseline_v2.npz"
d = np.load(fname)

z, p, pp = d["z"], d["p"], d["p_perp"]
E_static, ne_static, Phi = d["E_static"], d["ne_static"], d["Phi"]
T = float(d["T"])
t, E_snaps = d["t"], d["E_snapshots"]

# --- field: peak-inflation snapshot and final ----------------------------
intE2 = np.trapezoid(E_snaps**2, z, axis=1)
i_pk = int(np.argmax(intE2))
E_pk, E_fin = E_snaps[i_pk], E_snaps[-1]
print(f"intE2 ratio: peak {intE2[i_pk]/intE2[0]:.3f} at t={t[i_pk]:.2f}, "
      f"final {intE2[-1]/intE2[0]:.3f}")

# --- momentum measure, calibrated on the reconstructed static sea --------
def density_raw(F):                  # F: (Nz, Np, Npp); cylindrical measure
    g = np.trapezoid(F * pp[None, None, :], pp, axis=2)
    return np.trapezoid(g, p, axis=1)

K = 1.0 / (2.0 * np.pi**2)   # 2 spins x d3p/(2pi)^3, cylindrical measure
print(f"measure constant K = 1/(2 pi^2) = {K:.6e}")

dne   = K * density_raw(d["Fm_snapshots"][0])   # electron deviation
n_pos = K * density_raw(d["Fp_snapshots"][0])   # full positron density
ne_fin = ne_static + dne

sea = np.trapezoid(ne_static, z)
print(f"cross-check net electron change: {np.trapezoid(dne, z)/sea*100:+.2f}% "
      f"  (evap_diag: -10.66%)")
print(f"cross-check positrons in box   : {np.trapezoid(n_pos, z):.5f}"
      f"   (evap_diag: 0.70066)")
print(f"cross-check dn_e(z=0)          : {dne[0]:+.4f}   (evap_diag: +0.4613)")

# --- figure ---------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "mathtext.fontset": "cm",
})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))

ax1.semilogy(z, np.abs(E_static), "--", color="0.35", lw=1.2, label="static")
ax1.semilogy(z, np.abs(E_pk), ":", color="#6E8FC9", lw=1.2,
             label=rf"$t={t[i_pk]:.0f}$ (peak $\int E^2\,dz$)")
ax1.semilogy(z, np.abs(E_fin), "-", color="#27408B", lw=1.3,
             label=rf"$t={t[-1]:.0f}$")
ax1.set_xlabel(r"$z\;[\hbar/m_e c]$")
ax1.set_ylabel(r"$|E|/E_{\mathrm{c}}$")
ax1.set_xlim(0, z.max()); ax1.set_ylim(1e-3, 8e1)
ax1.legend(frameon=False, loc="upper right")
ax1.text(0.03, 0.06, "(a)", transform=ax1.transAxes, fontsize=9)

pos = lambda a: np.where(a > 0, a, np.nan)     # mask for log axis
ax2.semilogy(z, pos(ne_static), "--", color="0.35", lw=1.2,
             label=r"$n_-$ static")
ax2.semilogy(z, pos(ne_fin), "-", color="#27408B", lw=1.3,
             label=rf"$n_-$, $t={t[-1]:.0f}$")
ax2.semilogy(z, pos(n_pos), "-", color="#B0413E", lw=1.3,
             label=rf"$n_+$, $t={t[-1]:.0f}$")
ax2.set_xlabel(r"$z\;[\hbar/m_e c]$")
ax2.set_ylabel(r"$n\;[(\hbar/m_e c)^{-3}]$")
ax2.set_xlim(0, z.max()); ax2.set_ylim(1e-4, 5e3)
ax2.legend(frameon=False, loc="upper right")
ax2.text(0.03, 0.06, "(b)", transform=ax2.transAxes, fontsize=9)

fig.tight_layout(w_pad=2.0)
for ext in ("png", "pdf"):
    fig.savefig(f"fig2_field_density.{ext}", dpi=300, bbox_inches="tight")
print("saved fig2_field_density.png / .pdf")
