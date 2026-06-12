# -*- coding: utf-8 -*-
"""
Created on Fri May 15 17:00:46 2026

@author: dsotn

─── CHANGELOG ──────────────────────────────────────────────────────────────────
v06 vs v05
  • coil_field() unchanged (same optimized chunked version).
  • Demo: reworked geometry construction approach:
      - Finer z-resolution: dz = 0.05 → 0.0025 (20× finer within a unit cell).
      - Coarser r-resolution: dr = 0.01 → 0.025.
      - z_src spans only the half-cell: zmin to zsym = (zmax-zmin)/2 + zmin.
      - Within-unit-cell symmetry via zsym mirror:
          Zg_mirrored = 2*zsym - Zg  (same radial pattern at top/bottom of cell)
        vs v05 approach of mirroring M[::-1] along z.
      - Added scatter plot of active wire positions before field computation.
      - 5-pair stacking and anti-Helmholtz mirror logic unchanged from v05.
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


def coil_field(Rg, Zg, M, I, rf, zf, chunk=256):
    """
    Magnetic field (Br, Bz) at field points from 2D axisymmetric coil.

    M     : 2D array (Nz × Nr), same shape as Rg/Zg; 1=current, 0=empty
    I     : scalar or 2D array same shape as M — current per active cell [A]
    rf/zf : field coordinates (any shape, same shape)
    chunk : source chunk size for cache-efficient processing
    Returns: Br, Bz [T], same shape as rf/zf

    Optimizations vs v04:
      - Rs², dz², rho² each computed once (were computed 2-3x before)
      - E/a2 computed once, reused in both Bz and Br
      - Sources processed in chunks → working set fits in L3 cache
      - In-place accumulation, no full (Ns, Nf) temporaries held in memory
      - mu0/(2pi) = 2e-7 constant folded
    """
    MU0_2PI = 2e-7                        # μ₀ / (2π)

    sel = M.astype(bool)
    R_s = Rg[sel]                         # (Ns,)
    Z_s = Zg[sel]                         # (Ns,)

    I_arr = np.asarray(I, dtype=np.float64)
    I_s   = I_arr[sel] if I_arr.ndim > 0 else np.full(R_s.size, float(I_arr))

    rf      = np.asarray(rf, dtype=np.float64)
    zf      = np.asarray(zf, dtype=np.float64)
    shape   = rf.shape
    rho     = rf.ravel()                  # (Nf,)
    zfp     = zf.ravel()                  # (Nf,)

    # Precompute field-point quantities — small arrays, reused every chunk
    rho2    = rho * rho                   # (Nf,)
    on_axis = rho == 0

    Br_acc  = np.zeros(rho.size)
    Bz_acc  = np.zeros(rho.size)

    for start in range(0, R_s.size, chunk):
        end = min(start + chunk, R_s.size)

        R   = R_s[start:end, None]        # (nc, 1)
        Z   = Z_s[start:end, None]        # (nc, 1)
        c   = MU0_2PI * I_s[start:end, None]   # (nc, 1)
        Rs2 = R * R                       # (nc, 1) — reused in Bz and Br

        dz_  = zfp - Z                    # (nc, Nf)
        dz2  = dz_ * dz_                  # (nc, Nf) — reused in b2, Bz, Br

        b2   = (R + rho) ** 2 + dz2      # (nc, Nf)  β²
        a2   = (R - rho) ** 2 + dz2      # (nc, Nf)  α²
        m    = np.clip(4.0 * R * rho / b2, 0.0, 1.0 - 1e-10)

        K    = ellipk(m)                  # (nc, Nf)
        E    = ellipe(m)                  # (nc, Nf)

        Ea2  = E / a2                     # (nc, Nf) — reused in Bz and Br
        cs   = c / np.sqrt(b2)            # (nc, Nf)

        Bz_acc += np.sum(cs * (K + (Rs2 - rho2 - dz2) * Ea2), axis=0)

        with np.errstate(divide='ignore', invalid='ignore'):
            Br_chunk = cs * dz_ / rho * (-K + (Rs2 + rho2 + dz2) * Ea2)
        Br_chunk[:, on_axis] = 0.0
        Br_acc += np.sum(Br_chunk, axis=0)

    return Br_acc.reshape(shape), Bz_acc.reshape(shape)


# ── demo ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import time

    # Coil current
    Icoil = 1000.0

    # Limits for coil
    rmin, rmax, dr = 0.05, 0.4, 0.025
    zmin, zmax, dz = 0.05, 0.1, 0.0025
    zsym = (zmax - zmin)/2 + zmin

    # Create array of all possible cables
    r_src = np.arange(rmin, rmax + 0.5 * dr, dr)
    z_src = np.arange(zmin, zsym + 0.01 * dz, dz)

    Rg, Zg = np.meshgrid(r_src, z_src)   # (Nz, Nr)

    M = np.random.randint(0, 2, size=(len(z_src), len(r_src)))

    # Add symmetry of coils
    Rg = np.append(Rg, Rg, axis = 0)
    Zg = np.append(Zg, 2 * zsym - Zg, axis=0)
    M = np.append(M, M, axis = 0)

    plt.scatter((Rg*M)[Rg*M > 0], (Zg*M)[Zg*M > 0])
    plt.show()

    rf, zf = np.meshgrid(
        np.linspace(0.15, 0.30, 50),
        np.linspace(-0.03, 0.03, 7),
        )

    # 5 anti-Helmholtz pairs stacked along z
    distCoils = 2 * zmin
    hCoil     = zmax - zmin
    Rg = np.repeat(Rg, 5, axis=0)
    Zg_add = np.append(Zg,     Zg + 2*(distCoils + hCoil), axis=0)
    Zg_add = np.append(Zg_add, Zg + 4*(distCoils + hCoil), axis=0)
    Zg_add = np.append(Zg_add, Zg - 4*(distCoils + hCoil), axis=0)
    Zg     = np.append(Zg_add, Zg - 2*(distCoils + hCoil), axis=0)
    M = np.repeat(M, 5, axis=0)
    I = Icoil * np.ones_like(M, dtype=np.float64)

    # Mirror: add symmetric coil with negative current
    Rg = np.append(Rg, Rg, axis=0)
    Zg = np.append(Zg, -Zg, axis=0)
    M  = np.append(M, M, axis=0)
    I  = np.append(I, -I, axis=0)

    Ns_active = M.astype(bool).sum()
    Nf        = rf.size
    print(f"Active sources : {Ns_active}")
    print(f"Field points   : {Nf}")

    # Warm-up (JIT, page faults)
    _ = coil_field(Rg, Zg, M, I, rf, zf)

    # Timing
    N_rep = 20
    t0 = time.perf_counter()
    for _ in range(N_rep):
        Br, Bz = coil_field(Rg, Zg, M, I, rf, zf)
    t_opt = (time.perf_counter() - t0) / N_rep
    print(f"Optimized      : {t_opt * 1e3:.2f} ms/call")

    Bmag = np.sqrt(Br**2 + Bz**2)
    fig, ax = plt.subplots(figsize=(7, 5))
    cf = ax.contourf(rf, zf, np.log10(Bmag + 1e-12), 30, cmap="inferno")
    plt.colorbar(cf, ax=ax, label="log₁₀|B| [T]")
    ax.streamplot(rf, zf, Br, Bz, color="w", linewidth=0.5, density=1.5)
    ax.set_xlabel("r [m]"); ax.set_ylabel("z [m]")
    ax.set_title("Anti-Helmholtz (5 pairs) — B field")
    plt.tight_layout()
    plt.savefig("05_Antihelmholtz optimized.png", dpi=150)
    plt.show()
