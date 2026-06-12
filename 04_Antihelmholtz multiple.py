# -*- coding: utf-8 -*-
"""
Created on Fri May 15 17:00:46 2026

@author: dsotn

─── CHANGELOG ──────────────────────────────────────────────────────────────────
v04 vs v03
  • coil_field() signature changed:
      OLD: coil_field(rmin, rmax, dr, zmin, zmax, dz, M, I, rf, zf)
      NEW: coil_field(Rg, Zg, M, I, rf, zf)
    Caller now builds the meshgrid and passes it directly.
    Enables arbitrary (non-uniform / multi-group) geometries.
  • I parameter now supports per-cell current array (same shape as M),
    not just a scalar. If scalar, broadcast as before.
  • Demo: 5 anti-Helmholtz pairs stacked along z.
    Geometry built by manually repeating Rg and appending Zg offsets:
      steps = [0, ±2*step, ±4*step]  where step = distCoils + hCoil
    Full anti-Helmholtz mirror: Rg/Zg/M doubled, I sign flipped for mirror half.
  • Two coil_field calls replaced by one call on the combined (Rg, Zg, M, I).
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

def coil_field(Rg, Zg, M, I, rf, zf):
    """
    Magnetic field (Br, Bz) at field points from 2D axisymmetric coil.

    M     : 2D array (Nz × Nr), same shape as Rg/Zg; 1=current, 0=empty
    I     : scalar or 2D array same shape as M — current per active cell [A]
    rf/zf : field coordinates (scalar, 1D, or 2D arrays, same shape)
    Returns: Br, Bz [T], same shape as rf/zf

    Warning: singularity when field point coincides with a source loop (α² → 0).
    """
    mu0 = 4e-7 * np.pi

    sel  = M.astype(bool)
    R_s  = Rg[sel][:, None]             # (Ns, 1)
    Z_s  = Zg[sel][:, None]             # (Ns, 1)

    I_arr = np.asarray(I, dtype=float)
    if I_arr.ndim == 0:                  # scalar I
        I_s = float(I_arr)
    else:                                # array I, same shape as M
        I_s = I_arr[sel][:, None]        # (Ns, 1)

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
    c = mu0 * I_s / (2 * np.pi)         # (Ns, 1) or scalar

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
    import pandas as pd

    # Coil current
    Icoil = 1000.0

    # Limits for coil
    rmin, rmax, dr = 0.05, 0.4, 0.01
    zmin, zmax, dz = 0.05, 0.50, 0.05

    # The full fulling of coil
    r_src = np.arange(rmin, rmax + 0.5 * dr, dr)
    z_src = np.arange(zmin, zmax + 0.5 * dz, dz)
    Rg, Zg = np.meshgrid(r_src, z_src)         # (Nz, Nr)

    # Create 0 or 1 array where current applied
    M = np.random.randint(0, 2, size=(len(z_src), len(r_src)))

    path = r'C:\Users\dsotn\Desktop\Work\07_ML for field' + '\\'

    # Create array of required field quality
    rf_min, rf_max, nrf = 0.15, 0.30, 50
    zf_min, zf_max, nzf = -0.03, 0.03, 7

    rf, zf = np.meshgrid(
        np.linspace(rf_min, rf_max, nrf),
        np.linspace(zf_min, zf_max, nzf),
        )

    # 5 couples of anti-helmholts
    distCoils = 2*zmin
    hCoil = zmax - zmin
    # Repeat radial coordinates
    Rg = np.repeat(Rg, 5, axis = 0)
    # Add z-coordinates for other coils
    Zg_add = np.append(Zg, Zg + 2*(distCoils + hCoil), axis = 0)
    Zg_add = np.append(Zg_add, Zg + 4*(distCoils + hCoil), axis = 0)
    Zg_add = np.append(Zg_add, Zg - 4*(distCoils + hCoil), axis = 0)
    Zg = np.append(Zg_add, Zg - 2*(distCoils + hCoil), axis = 0)
    # Repeat 0 or 1 matrix
    M = np.repeat(M, 5, axis = 0)

    # Applied current
    I = Icoil*np.ones_like(M)

    # Adding symmetric coil with negative current
    Rg = np.append(Rg, Rg, axis = 0)
    Zg = np.append(Zg, -Zg, axis = 0)
    M = np.append(M, M, axis = 0)
    I = np.append(I, -I, axis = 0)

    Br, Bz = coil_field(Rg, Zg, M, I, rf, zf)

    Bmag = np.sqrt(Br**2 + Bz**2)
    fig, ax = plt.subplots(figsize=(7, 5))
    cf = ax.contourf(rf, zf, np.log10(Bmag + 1e-12), 30, cmap="inferno")
    plt.colorbar(cf, ax=ax, label="log₁₀|B| [T]")
    ax.streamplot(rf, zf, Br, Bz, color="w", linewidth=0.5, density=1.5)
    ax.set_xlabel("r [m]"); ax.set_ylabel("z [m]")
    ax.set_title("Axisymmetric coil — B field")
    plt.tight_layout()
    # plt.savefig("coil_field.png", dpi=150)
    plt.show()
