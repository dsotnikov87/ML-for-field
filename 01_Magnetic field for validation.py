# -*- coding: utf-8 -*-
"""
Created on Fri May 15 17:00:46 2026

@author: dsotn

─── CHANGELOG ──────────────────────────────────────────────────────────────────
v01 (this file) — Initial implementation
  • coil_field(rmin, rmax, dr, zmin, zmax, dz, M, I, rf, zf)
    Builds Rg/Zg meshgrid internally from range params.
    I is a scalar applied uniformly to all active cells.
  • Demo: solid rectangular coil cross-section (M = all-ones),
    single coil, log-contour + streamplot visualization.
─────────────────────────────────────────────────────────────────────────────────
"""

# Formula (Simpson et al. 2001, NASA TM-2001-211014):

  # m = 4Rρ / ((R+ρ)² + Δz²)

  # Bz = μ₀I/(2π) · 1/√β² · [K(m) + (R²−ρ²−Δz²)/α² · E(m)]
  # Br = μ₀I/(2π) · Δz/(ρ√β²) · [−K(m) + (R²+ρ²+Δz²)/α² · E(m)]

  # β² = (R+ρ)²+Δz²,  α² = (R−ρ)²+Δz²

  # K, E = complete elliptic integrals, parameter m (scipy convention).

import numpy as np
from scipy.special import ellipk, ellipe


def coil_field(rmin, rmax, dr, zmin, zmax, dz, M, I, rf, zf):
    """
    Magnetic field (Br, Bz) at field points from 2D axisymmetric coil.

    M     : 2D array (Nz × Nr), same shape as meshgrid(r, z); 1=current, 0=empty
    I     : current per active cell [A]
    rf/zf : field coordinates (scalar, 1D, or 2D arrays, same shape)
    Returns: Br, Bz [T], same shape as rf/zf

    Warning: singularity when field point coincides with a source loop (α² → 0).
    """
    mu0 = 4e-7 * np.pi

    r = np.arange(rmin, rmax + 0.5 * dr, dr)
    z = np.arange(zmin, zmax + 0.5 * dz, dz)
    Rg, Zg = np.meshgrid(r, z)          # (Nz, Nr)

    sel  = M.astype(bool)
    R_s  = Rg[sel][:, None]             # (Ns, 1)
    Z_s  = Zg[sel][:, None]             # (Ns, 1)

    rf  = np.asarray(rf, dtype=float)
    zf  = np.asarray(zf, dtype=float)
    shape = rf.shape

    rho = rf.ravel()[None, :]            # (1, Nf)
    zfp = zf.ravel()[None, :]            # (1, Nf)

    dz_  = zfp - Z_s                    # (Ns, Nf)
    b2   = (R_s + rho)**2 + dz_**2      # β²
    a2   = (R_s - rho)**2 + dz_**2      # α²
    m    = np.clip(4 * R_s * rho / b2, 0.0, 1.0 - 1e-10)

    K = ellipk(m)
    E = ellipe(m)
    s = np.sqrt(b2)
    c = mu0 * I / (2 * np.pi)

    Bz_ = c / s * (K + (R_s**2 - rho**2 - dz_**2) / a2 * E)

    with np.errstate(divide='ignore', invalid='ignore'):
        Br_ = c * dz_ / (rho * s) * (-K + (R_s**2 + rho**2 + dz_**2) / a2 * E)
    Br_ = np.where(rho == 0, 0.0, Br_)  # Br=0 on axis by symmetry

    return (
            np.sum(Br_, axis=0).reshape(shape),
            np.sum(Bz_, axis=0).reshape(shape),
            )


# ── demo ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    rmin, rmax, dr = 0.05, 0.15, 0.01
    zmin, zmax, dz = -0.05, 0.05, 0.01
    r_src = np.arange(rmin, rmax + 0.5 * dr, dr)
    z_src = np.arange(zmin, zmax + 0.5 * dz, dz)
    M = np.ones((len(z_src), len(r_src)))   # solid rectangular coil cross-section
    I = 1000.0

    rf, zf = np.meshgrid(
        np.linspace(0.001, 0.30, 120),
        np.linspace(-0.20, 0.20, 120),
        )
    Br, Bz = coil_field(rmin, rmax, dr, zmin, zmax, dz, M, I, rf, zf)

    Bmag = np.sqrt(Br**2 + Bz**2)
    fig, ax = plt.subplots(figsize=(7, 5))
    cf = ax.contourf(rf, zf, np.log10(Bmag + 1e-12), 30, cmap="inferno")
    plt.colorbar(cf, ax=ax, label="log₁₀|B| [T]")
    ax.streamplot(rf, zf, Br, Bz, color="w", linewidth=0.5, density=1.5)
    ax.set_xlabel("r [m]"); ax.set_ylabel("z [m]")
    ax.set_title("Axisymmetric coil — B field")
    plt.tight_layout()
    plt.savefig("coil_field.png", dpi=150)
    plt.show()
