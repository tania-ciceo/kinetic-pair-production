"""
Post-processing diagnostics and plotting.
"""
from __future__ import annotations

import os
import numpy as np

try:

    import matplotlib.pyplot as plt
except ImportError:
    plt = None


M_E_ERG = 8.1871057769e-7
Z_WINDOW = 30.0   # pair creation region used for the inflation factor of the article


def positron_density(history, z, p, p_perp):
    """n_+(z, t) = 1/(2pi^2) integral dp_z integral p_perp dp_perp F_plus_dev."""
    Fp = np.array(history.Fp_snapshots)   # (n_t, Nz, Np_z, Np_perp)
    int_perp = np.trapezoid(Fp * p_perp, p_perp, axis=3)
    int_z = np.trapezoid(int_perp, p, axis=2)
    return int_z / (2.0 * np.pi**2)


def positron_mean_energy(history, z, p, p_perp):
    """<eps_+>(t) integrated over z."""
    PZ, PPERP = np.meshgrid(p, p_perp, indexing='ij')
    eps_l = np.sqrt(PZ**2 + PPERP**2 + 1.0)
    Fp = np.array(history.Fp_snapshots)
    
    n_z_perp = np.trapezoid(Fp * p_perp, p_perp, axis=3)
    e_z_perp = np.trapezoid(Fp * eps_l * p_perp, p_perp, axis=3)
    
    n_p = np.trapezoid(n_z_perp, z, axis=1)
    e_p = np.trapezoid(e_z_perp, z, axis=1)
    
    n_tot = np.trapezoid(n_p, p, axis=1) / (2.0 * np.pi**2)
    e_tot = np.trapezoid(e_p, p, axis=1) / (2.0 * np.pi**2)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(n_tot > 0, e_tot/n_tot, 0.0)


def positron_exit_mean_energy(history, p, p_perp) -> np.ndarray:
    """Mean energy of positrons exiting at z_max (v_z > 0), per time snapshot."""
    Fp = np.array(history.Fp_snapshots)   # (n_t, Nz, Np, Np_perp)
    Fp_exit = Fp[:, -1, :, :]             # (n_t, Np, Np_perp)

    PZ, PPERP = np.meshgrid(p, p_perp, indexing='ij')
    eps_l = np.sqrt(PZ**2 + PPERP**2 + 1.0)
    vz = PZ / eps_l
    outgoing = np.where(vz > 0, vz, 0.0)

    flux_n = np.trapezoid(
        np.trapezoid(Fp_exit * outgoing[None] * p_perp, p_perp, axis=2), p, axis=1)
    flux_e = np.trapezoid(
        np.trapezoid(Fp_exit * eps_l[None] * outgoing[None] * p_perp, p_perp, axis=2), p, axis=1)

    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(flux_n > 0, flux_e / flux_n, 0.0)


def pair_luminosity_cgs(history, z, p, p_perp) -> float:
    """Time-averaged pair luminosity (erg/s).

    Computed from the energy flux of positrons exiting at z_max, not from
    the in-box mean energy (which is dominated by slow, freshly created
    positrons and severely underestimates the exit energy)."""
    rates = np.array(history.rate)
    eps_exit = positron_exit_mean_energy(history, p, p_perp)
    L_t = eps_exit * M_E_ERG * rates
    t = np.array(history.t)
    if t.size < 2:
        return float(L_t[0]) if L_t.size > 0 else 0.0
    return float(np.trapezoid(L_t, t) / (t[-1] - t[0]))


def field_energy_ratio(E, E_static, z, z_window=None) -> float:
    """Field energy inflation factor, the integral of E^2 dz for the field E
    divided by the same integral for the static field. With z_window the
    integrals run over z <= z_window only. The article quotes z_window = 30,
    the pair creation region, because the full domain value grows with z_max
    through the uniform residual field beyond the positron front."""
    z = np.asarray(z, dtype=float)
    m = np.ones(z.shape, dtype=bool) if z_window is None else z <= z_window
    den = float(np.trapezoid(np.asarray(E_static)[m]**2, z[m]))
    num = float(np.trapezoid(np.asarray(E)[m]**2, z[m]))
    return num / den if den > 0 else float('nan')


def peak_field_ratio(history) -> float:
    """Largest |E| reached during the run divided by the initial peak |E|.
    It follows transient changes of the surface field and is not the field
    energy inflation factor of the article (see field_energy_ratio)."""
    Es = np.array(history.E_snapshots)
    if Es.shape[0] == 0:
        return 1.0
    peak = float(np.max(np.abs(Es)))
    initial = float(np.max(np.abs(Es[0])))
    return peak / initial if initial > 0 else 1.0


def make_plots(history, z, p, p_perp, E_static, outdir: str = './plots',
               T: float = None):
    """Standard diagnostic plots."""
    if plt is None:
        print('matplotlib not installed; skipping plots')
        return
    os.makedirs(outdir, exist_ok=True)

    t = np.array(history.t)
    rate = np.array(history.rate)
    peakE = np.array(history.peakE)

    title_T = f', T = {T:.1f} m_e' if T is not None else ''

    # 1. Rate vs time
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(t, rate, 'o-')
    ax.set_yscale('log')
    ax.set_xlabel(r'$t\;[\hbar/(m_e c^2)]$')
    ax.set_ylabel(r'$\dot N_\pm\;[\mathrm{s}^{-1}]$')
    ax.set_title('Pair production rate' + title_T)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, '1_rate.png'), dpi=140)
    plt.close(fig)

    # 2. Peak field vs time
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(t, peakE, 'o-')
    ax.axhline(np.max(np.abs(E_static)), ls='--', color='k', alpha=0.4,
               label='initial peak')
    ax.set_xlabel(r'$t\;[\hbar/(m_e c^2)]$')
    ax.set_ylabel(r'$\max_z |E|/E_c$')
    ax.set_title('Peak field' + title_T)
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, '2_peakE.png'), dpi=140)
    plt.close(fig)

    # 3. E(z, t) at multiple times
    Es = np.array(history.E_snapshots)
    if Es.shape[0] > 1:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        cmap = plt.cm.viridis
        n = Es.shape[0]
        for k in range(0, n, max(1, n // 6)):
            ax.plot(z, np.abs(Es[k]), color=cmap(k/(n-1)),
                    label=f't={t[k]:.2f}')
        ax.plot(z, np.abs(E_static), 'k--', lw=1.0, alpha=0.6, label='E_static')
        ax.set_xlabel(r'$z\;[\hbar/(m_e c)]$')
        ax.set_ylabel(r'$|E|/E_c$')
        ax.set_yscale('log')
        ax.set_title('Electric field evolution' + title_T)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, '3_E_z_t.png'), dpi=140)
        plt.close(fig)

    # 4. n_+(z, t)
    if Es.shape[0] > 1:
        n_p = positron_density(history, z, p, p_perp)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for k in range(0, n_p.shape[0], max(1, n_p.shape[0] // 6)):
            ax.plot(z, n_p[k], color=cmap(k/(n_p.shape[0]-1)),
                    label=f't={t[k]:.2f}')
        ax.set_xlabel(r'$z\;[\hbar/(m_e c)]$')
        ax.set_ylabel(r'$n_+(z)\;[m_e^3]$')
        ax.set_title('Positron density' + title_T)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, '4_n_plus.png'), dpi=140)
        plt.close(fig)

    print(f'Plots written to {outdir}/')


def summary(history, z, p, p_perp, E_static, Prakapenia_ref=None):
    """Print a concise summary of the run."""
    rates = np.array(history.rate)
    t = np.array(history.t)
    mean_rate = (float(np.trapezoid(rates, t)) / (t[-1] - t[0])
                 if t.size > 1 else float(rates[0]))
    L = pair_luminosity_cgs(history, z, p, p_perp)
    Es = np.array(history.E_snapshots)
    if Es.ndim == 2 and Es.shape[0] > 0:
        infl = field_energy_ratio(Es[-1], E_static, z, z_window=Z_WINDOW)
        infl_full = field_energy_ratio(Es[-1], E_static, z)
    else:
        infl = infl_full = float('nan')
    peak = peak_field_ratio(history)

    print()
    print(f'  initial dN/dt = {rates[0]:.3e} s^-1')
    print(f'  final dN/dt = {rates[-1]:.3e} s^-1')
    print(f'  mean dN/dt = {mean_rate:.3e} s^-1')
    print(f'  pair luminosity = {L:.3e} erg/s')
    print(f'  field energy inflation, z < {Z_WINDOW:g} = {infl:.3f}')
    print(f'  field energy inflation, full domain = {infl_full:.3f}')
    print(f'  peak field ratio = {peak:.3f}')

    if Prakapenia_ref is not None:
        N_ref, L_ref = Prakapenia_ref
        print(f'  PV2024 dN/dt = {N_ref:.3e} s^-1')
        print(f'  PV2024 pair luminosity = {L_ref:.3e} erg/s')
        print(f'  mean dN/dt / PV2024 = {mean_rate/N_ref:.3f}')
        print(f'  pair luminosity / PV2024 = {L/L_ref:.3f}')

    return dict(mean_rate=mean_rate, L=L, inflation=infl,
                inflation_full=infl_full, peak_field_ratio=peak)
