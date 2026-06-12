# -*- coding: utf-8 -*-
"""
Created on Fri May 15 17:00:46 2026

@author: dsotn

─── CHANGELOG ──────────────────────────────────────────────────────────────────
v07 vs v06 — first genetic algorithm (GA) optimization
  • Added build_geometry(M_base, r_src, z_src, Icoil, zmin, zmax):
      Encapsulates the geometry construction from v06 (zsym mirror +
      5-pair z-stack + anti-Helmholtz z=0 mirror) into one reusable function.
      Takes a half-cell M_base; returns full Rg, Zg, M, I for coil_field.
  • Added uniformity(Br):
      Fitness metric: (max − min) / mean of |Br| over field region.
      Lower = more uniform radial field.
  • Added evaluate_M(M_base, ...):
      Thin wrapper: build_geometry → coil_field → uniformity.
  • Added genetic_algorithm(...):
      Binary chromosome GA optimizing M_base for Br uniformity.
        - Tournament selection (k=3).
        - Single-point crossover (p_cross).
        - Bit-flip mutation (p_mut).
        - Alien injection each generation (alien_frac × pop_size random
          individuals) to maintain diversity.
        - Elitism: best individual always carried to next generation.
        - Stops when uniformity ≤ target or max_gen reached.
      Returns best_M, best_score, history.
  • Demo: plots convergence curve, best-M wire layout, and Br field map.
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


# ── geometry builder ──────────────────────────────────────────────────────────

def build_geometry(M_base, r_src, z_src, Icoil, zmin, zmax):
    """
    Expand M_base (Nz_half × Nr) into full anti-Helmholtz geometry.
    Returns Rg, Zg, M, I ready for coil_field.
    """
    Rg_h, Zg_h = np.meshgrid(r_src, z_src)
    zsym      = (zmax - zmin) / 2.0 + zmin
    distCoils = 2 * zmin
    hCoil     = zmax - zmin

    # z-mirror symmetry within one unit cell
    Rg = np.append(Rg_h,  Rg_h,              axis=0)
    Zg = np.append(Zg_h,  2*zsym - Zg_h,     axis=0)
    M  = np.append(M_base, M_base,            axis=0)

    # stack 5 anti-Helmholtz pairs along z
    step = distCoils + hCoil
    Rg = np.repeat(Rg, 5, axis=0)
    Zg0 = Zg.copy()
    Zg_all = np.concatenate([
        Zg0,
        Zg0 + 2*step,
        Zg0 + 4*step,
        Zg0 - 4*step,
        Zg0 - 2*step,
    ], axis=0)
    Zg = Zg_all
    M  = np.repeat(M, 5, axis=0)
    I  = Icoil * np.ones_like(M, dtype=np.float64)

    # mirror with negative current (anti-Helmholtz)
    Rg = np.append(Rg,  Rg,  axis=0)
    Zg = np.append(Zg, -Zg,  axis=0)
    M  = np.append(M,   M,   axis=0)
    I  = np.append(I,  -I,   axis=0)

    return Rg, Zg, M, I


# ── fitness ───────────────────────────────────────────────────────────────────

def uniformity(Br):
    """(max - min) / mean of |Br| over field region. Lower = more uniform."""
    Br_abs = np.abs(Br).ravel()
    mean   = np.mean(Br_abs)
    if mean < 1e-14:
        return np.inf
    return (Br_abs.max() - Br_abs.min()) / mean


def evaluate_M(M_base, r_src, z_src, Icoil, zmin, zmax, rf, zf):
    """Return uniformity score for a given M_base. Lower = better."""
    if M_base.sum() == 0:
        return np.inf
    Rg, Zg, M, I = build_geometry(M_base, r_src, z_src, Icoil, zmin, zmax)
    Br, _ = coil_field(Rg, Zg, M, I, rf, zf)
    return uniformity(Br)


# ── genetic algorithm ─────────────────────────────────────────────────────────

def genetic_algorithm(r_src, z_src, Icoil, zmin, zmax, rf, zf,
                      pop_size=100, max_gen=20, target=0.05,
                      p_cross=0.8, p_mut=0.02, alien_frac=0.10, seed=42):
    """
    Optimize binary M_base for uniform |Br| in field region.

    Stops when uniformity <= target (5%) or max_gen reached.
    alien_frac : fraction of population replaced with random individuals each gen.
    Returns best_M, best_score, history list.
    """
    rng        = np.random.default_rng(seed)
    shape      = (len(z_src), len(r_src))
    n_gene     = shape[0] * shape[1]
    n_aliens   = max(1, int(round(pop_size * alien_frac)))

    # initialize population — random binary chromosomes
    pop  = rng.integers(0, 2, size=(pop_size, n_gene), dtype=np.int8)
    fits = np.full(pop_size, np.inf)

    best_M     = None
    best_score = np.inf
    history    = []

    print(f"GA start | pop={pop_size} | max_gen={max_gen} | "
          f"target={target*100:.0f}% | aliens={n_aliens}/gen")
    print(f"Genome size: {n_gene} bits  ({shape[0]} z × {shape[1]} r)")
    print("-" * 60)

    for gen in range(max_gen):

        # evaluate entire population
        for i, ind in enumerate(pop):
            fits[i] = evaluate_M(ind.reshape(shape), r_src, z_src,
                                  Icoil, zmin, zmax, rf, zf)

        idx_best = int(np.argmin(fits))
        if fits[idx_best] < best_score:
            best_score = fits[idx_best]
            best_M     = pop[idx_best].reshape(shape).copy()

        history.append(best_score)
        active = pop[idx_best].sum()
        print(f"Gen {gen+1:3d}/{max_gen} | "
              f"best={best_score*100:6.2f}%  "
              f"mean={np.mean(fits[fits < np.inf])*100:6.2f}%  "
              f"active coils={active}")

        if best_score <= target:
            print(f"\nTarget {target*100:.0f}% uniformity reached at gen {gen+1}.")
            break

        # ── selection (tournament k=3) ────────────────────────────────────
        def tournament(k=3):
            idx = rng.choice(pop_size, k, replace=False)
            return pop[idx[np.argmin(fits[idx])]].copy()

        new_pop = [pop[idx_best].copy()]          # elitism: carry best forward

        # fill up to (pop_size - n_aliens) via crossover + mutation
        slots = pop_size - n_aliens
        while len(new_pop) < slots:
            p1 = tournament()
            p2 = tournament()

            # single-point crossover
            if rng.random() < p_cross:
                pt = int(rng.integers(1, n_gene))
                c1 = np.concatenate([p1[:pt], p2[pt:]])
                c2 = np.concatenate([p2[:pt], p1[pt:]])
            else:
                c1, c2 = p1.copy(), p2.copy()

            # bit-flip mutation
            for child in (c1, c2):
                flip = rng.random(n_gene) < p_mut
                child[flip] ^= 1
                new_pop.append(child)
                if len(new_pop) >= slots:
                    break

        # inject random aliens to maintain diversity
        aliens = rng.integers(0, 2, size=(n_aliens, n_gene), dtype=np.int8)
        new_pop.extend(list(aliens))

        pop = np.array(new_pop[:pop_size], dtype=np.int8)

    if best_score > target:
        print(f"\nMax generations reached. Best uniformity: {best_score*100:.2f}%")

    return best_M, best_score, history


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Coil current
    Icoil = 2500.0

    # Coil space limits
    rmin, rmax, dr = 0.05, 0.4, 0.01
    zmin, zmax, dz = 0.05, 0.50, 0.05

    r_src = np.arange(rmin, rmax + 0.5*dr, dr)
    zsym  = (zmax - zmin) / 2.0 + zmin
    z_src = np.arange(zmin, zsym + 0.01*dz, dz)

    # Field region to optimize for uniform Br
    rf, zf = np.meshgrid(
        np.arange(0.15, 0.30, 5e-3),
        np.linspace(0, 0.03, 3),
    )

    # ── run GA ───────────────────────────────────────────────────────────────
    best_M, best_score, history = genetic_algorithm(
        r_src, z_src, Icoil, zmin, zmax, rf, zf,
        pop_size = 200,
        max_gen  = 10,
        target   = 0.05,
        p_cross  = 0.50,
        p_mut    = 0.1,
        seed     = 32,
    )

    # ── compute field for best M ──────────────────────────────────────────────
    Rg, Zg, M_full, I_full = build_geometry(best_M, r_src, z_src,
                                             Icoil, zmin, zmax)
    Br, Bz = coil_field(Rg, Zg, M_full, I_full, rf, zf)

    print(f"\nBest M active coils (half): {best_M.sum()}")
    print(f"Br uniformity (max-min)/mean: {best_score*100:.2f}%")

    # ── plot 1: convergence ───────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(range(1, len(history)+1), [h*100 for h in history], "o-", lw=2)
    ax.axhline(5.0, color="r", ls="--", label="5% target")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best uniformity (max-min)/mean  [%]")
    ax.set_title("GA convergence — Br uniformity")
    ax.legend()
    plt.tight_layout()
    plt.savefig("C:/Users/dsotn/Desktop/Work/07_ML for field/07_GA_convergence.png", dpi=150)
    plt.show()

    # ── plot 2: best M layout ─────────────────────────────────────────────────
    Rg_h, Zg_h = np.meshgrid(r_src, z_src)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(Rg_h[best_M.astype(bool)], Zg_h[best_M.astype(bool)],
               s=20, c="steelblue", label="active")
    ax.scatter(Rg_h[~best_M.astype(bool)], Zg_h[~best_M.astype(bool)],
               s=5, c="lightgray", label="empty")
    ax.set_xlabel("r [m]"); ax.set_ylabel("z [m]")
    ax.set_title(f"Best M (half cell) — uniformity {best_score*100:.2f}%")
    ax.legend()
    plt.tight_layout()
    plt.savefig("C:/Users/dsotn/Desktop/Work/07_ML for field/07_GA_best_M.png", dpi=150)
    plt.show()

    # ── plot 3: Br map in field region ────────────────────────────────────────
    Bmag = np.sqrt(Br**2 + Bz**2)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    cf0 = axes[0].contourf(rf*100, zf*100, np.abs(Br)*1e3, 30, cmap="plasma")
    plt.colorbar(cf0, ax=axes[0], label="|Br| [mT]")
    axes[0].set_xlabel("r [cm]"); axes[0].set_ylabel("z [cm]")
    axes[0].set_title(f"|Br| — uniformity {best_score*100:.2f}%")

    cf1 = axes[1].contourf(rf*100, zf*100, np.log10(Bmag + 1e-12), 30, cmap="inferno")
    plt.colorbar(cf1, ax=axes[1], label="log₁₀|B| [T]")
    axes[1].streamplot(rf*100, zf*100, Br, Bz, color="w", linewidth=0.5, density=1.5)
    axes[1].set_xlabel("r [cm]"); axes[1].set_ylabel("z [cm]")
    axes[1].set_title("B field (stream)")

    plt.tight_layout()
    plt.savefig("C:/Users/dsotn/Desktop/Work/07_ML for field/07_GA_Br_field.png", dpi=150)
    plt.show()
