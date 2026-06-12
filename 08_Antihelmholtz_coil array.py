# -*- coding: utf-8 -*-
"""
Created on Fri May 15 17:00:46 2026

@author: dsotn

─── CHANGELOG ──────────────────────────────────────────────────────────────────
v08 vs v07
  • build_geometry(): added mirror_sign parameter.
      mirror_sign = -1 : anti-Helmholtz (z-mirror uses opposite current, default)
      mirror_sign = +1 : Helmholtz      (z-mirror uses same current)
    M row order at zsym mirror changed: M_base[::-1] instead of M_base (cosmetic).
  • Added inductance functions:
      neumann_mutual(R1, Z1, R2, Z2)     — Neumann formula via elliptic integrals
      self_inductance_loop(R, wire_radius) — Lorenz-Wheeler formula
      central_coil_inductance(M_base, ...) — total effective L of central AH unit:
          L_eff = L_pos + L_neg - 2·M_cross
  • GA extended:
      - Added n_keep: tracks top-n unique configurations across all generations.
      - Added seen dict for genome deduplication (bytes(ind) → best score).
      - mirror_sign forwarded to evaluate_M / build_geometry.
      - Returns (best_M, best_score, history, top_n).
  • Added save_configuration(): saves Rg/Zg CSV and inductance TXT for each config.
  • Demo: ±I current direction comparison (verifies Br_neg = -Br_pos).
  • Grid: dr=0.0025, dz=0.0025 (finer than v07).
─────────────────────────────────────────────────────────────────────────────────
"""

# Formula (Simpson et al. 2001, NASA TM-2001-211014):

  # m = 4Rρ / ((R+ρ)² + Δz²)

  # Bz = μ₀I/(2π) · 1/√β² · [K(m) + (R²−ρ²−Δz²)/α² · E(m)]
  # Br = μ₀I/(2π) · Δz/(ρ√β²) · [−K(m) + (R²+ρ²+Δz²)/α² · E(m)]

  # β² = (R+ρ)²+Δz²,  α² = (R−ρ)²+Δz²

  # K, E = complete elliptic integrals, parameter m (scipy convention).

import numpy as np
import os
from scipy.special import ellipk, ellipe


# ── field solver ──────────────────────────────────────────────────────────────

def coil_field(Rg, Zg, M, I, rf, zf, chunk=256):
    """
    Magnetic field (Br, Bz) at field points from 2D axisymmetric coil.

    M     : 2D array (Nz × Nr), same shape as Rg/Zg; 1=current, 0=empty
    I     : scalar or 2D array same shape as M — current per active cell [A]
    rf/zf : field coordinates (any shape, same shape)
    chunk : source chunk size for cache-efficient processing
    Returns: Br, Bz [T], same shape as rf/zf
    """
    MU0_2PI = 2e-7

    sel = M.astype(bool)
    R_s = Rg[sel]
    Z_s = Zg[sel]

    I_arr = np.asarray(I, dtype=np.float64)
    I_s   = I_arr[sel] if I_arr.ndim > 0 else np.full(R_s.size, float(I_arr))

    rf    = np.asarray(rf, dtype=np.float64)
    zf    = np.asarray(zf, dtype=np.float64)
    shape = rf.shape
    rho   = rf.ravel()
    zfp   = zf.ravel()

    rho2    = rho * rho
    on_axis = rho == 0
    Br_acc  = np.zeros(rho.size)
    Bz_acc  = np.zeros(rho.size)

    for start in range(0, R_s.size, chunk):
        end = min(start + chunk, R_s.size)

        R   = R_s[start:end, None]
        Z   = Z_s[start:end, None]
        c   = MU0_2PI * I_s[start:end, None]
        Rs2 = R * R

        dz_  = zfp - Z
        dz2  = dz_ * dz_

        b2   = (R + rho) ** 2 + dz2
        a2   = (R - rho) ** 2 + dz2
        m    = np.clip(4.0 * R * rho / b2, 0.0, 1.0 - 1e-10)

        K    = ellipk(m)
        E    = ellipe(m)

        Ea2  = E / a2
        cs   = c / np.sqrt(b2)

        Bz_acc += np.sum(cs * (K + (Rs2 - rho2 - dz2) * Ea2), axis=0)

        with np.errstate(divide='ignore', invalid='ignore'):
            Br_chunk = cs * dz_ / rho * (-K + (Rs2 + rho2 + dz2) * Ea2)
        Br_chunk[:, on_axis] = 0.0
        Br_acc += np.sum(Br_chunk, axis=0)

    return Br_acc.reshape(shape), Bz_acc.reshape(shape)


# ── geometry builder ──────────────────────────────────────────────────────────

def build_geometry(M_base, r_src, z_src, Icoil, zmin, zmax, mirror_sign=-1):
    """
    Expand M_base (Nz_half × Nr) into full coil geometry.
    mirror_sign = -1 : anti-Helmholtz (opposite currents in z-mirror)
    mirror_sign = +1 : Helmholtz      (same current in z-mirror)
    Returns Rg, Zg, M, I ready for coil_field.
    """
    Rg_h, Zg_h = np.meshgrid(r_src, z_src)
    zsym      = (zmax - zmin) / 2.0 + zmin
    distCoils = 2 * zmin
    hCoil     = zmax - zmin

    Rg = np.append(Rg_h,   Rg_h[::-1],           axis=0)
    Zg = np.append(Zg_h,   2*zsym - Zg_h,  axis=0)
    M  = np.append(M_base, M_base[::-1],          axis=0)

    step = distCoils + hCoil
    Rg   = np.repeat(Rg, 5, axis=0)
    Zg0  = Zg.copy()
    Zg   = np.concatenate([
        Zg0,
        Zg0 + 2*step,
        Zg0 + 4*step,
        Zg0 - 4*step,
        Zg0 - 2*step,
    ], axis=0)
    M = np.repeat(M, 5, axis=0)
    I = Icoil * np.ones_like(M, dtype=np.float64)

    # mirror_sign=-1 → anti-Helmholtz (I_mirror = -I)
    # mirror_sign=+1 → Helmholtz      (I_mirror = +I)
    Rg = np.append(Rg,  Rg,              axis=0)
    Zg = np.append(Zg, -Zg,              axis=0)
    M  = np.append(M,   M,               axis=0)
    I  = np.append(I,   mirror_sign * I, axis=0)

    return Rg, Zg, M, I


# ── fitness ───────────────────────────────────────────────────────────────────

def uniformity(Br):
    """(max - min) / mean of |Br|. Lower = more uniform."""
    Br_abs = np.abs(Br).ravel()
    mean   = np.mean(Br_abs)
    if mean < 1e-14:
        return np.inf
    return (Br_abs.max() - Br_abs.min()) / mean


def evaluate_M(M_base, r_src, z_src, Icoil, zmin, zmax, rf, zf, mirror_sign=-1):
    """Return uniformity score for a given M_base. Lower = better."""
    if M_base.sum() == 0:
        return np.inf
    Rg, Zg, M, I = build_geometry(M_base, r_src, z_src, Icoil, zmin, zmax,
                                   mirror_sign=mirror_sign)
    Br, _ = coil_field(Rg, Zg, M, I, rf, zf)
    return uniformity(Br)


# ── inductance ────────────────────────────────────────────────────────────────

def neumann_mutual(R1, Z1, R2, Z2):
    """
    Neumann mutual inductance [H] between two coaxial circular loops.
    Uses complete elliptic integrals (scipy parameter convention m = k²).
    """
    MU0 = 4e-7 * np.pi
    dz2 = (Z1 - Z2) ** 2
    denom = (R1 + R2) ** 2 + dz2
    if denom < 1e-30:
        return 0.0
    m = np.clip(4.0 * R1 * R2 / denom, 0.0, 1.0 - 1e-10)
    K = float(ellipk(m))
    E = float(ellipe(m))
    return MU0 * np.sqrt(R1 * R2) * ((2 - m) * K - 2 * E) / np.sqrt(m)


def self_inductance_loop(R, wire_radius):
    """
    Approximate self-inductance [H] of a single thin circular loop.
    Lorenz-Wheeler formula: L = μ₀R [ln(8R/a) - 2].
    """
    MU0 = 4e-7 * np.pi
    ratio = 8.0 * R / wire_radius
    if ratio <= 1.0:
        return 0.0
    return MU0 * R * (np.log(ratio) - 2.0)


def central_coil_inductance(M_base, r_src, z_src, zmin, zmax, wire_radius):
    """
    Total effective inductance [H] of the central anti-Helmholtz unit.

    Central unit = the coil group near z=0 (no z-offset in the 5-pair stack).
    It has two sub-groups with opposite currents:
      pos group : loops at (Rg_h, Zg_h) and (Rg_h, 2*zsym - Zg_h)
      neg group : same radii, z-mirrored to negative z, opposite current

    L_eff = L_pos + L_neg - 2 * M_cross  (anti-Helmholtz sign)
    """
    Rg_h, Zg_h = np.meshgrid(r_src, z_src)
    zsym = (zmax - zmin) / 2.0 + zmin
    sel  = M_base.astype(bool)

    # positive group: z-mirrored pair within one unit cell
    R_p = np.concatenate([Rg_h[sel], Rg_h[sel]])
    Z_p = np.concatenate([Zg_h[sel], 2*zsym - Zg_h[sel]])

    # negative group: z-flipped (anti-Helmholtz mirror)
    R_n = R_p.copy()
    Z_n = -Z_p

    N = len(R_p)

    def group_inductance(R_arr, Z_arr):
        L = sum(self_inductance_loop(R_arr[i], wire_radius) for i in range(N))
        for i in range(N):
            for j in range(i + 1, N):
                L += 2.0 * neumann_mutual(R_arr[i], Z_arr[i], R_arr[j], Z_arr[j])
        return L

    L_pos   = group_inductance(R_p, Z_p)
    L_neg   = group_inductance(R_n, Z_n)   # same by symmetry, computed for clarity

    M_cross = 0.0
    for i in range(N):
        for j in range(N):
            M_cross += neumann_mutual(R_p[i], Z_p[i], R_n[j], Z_n[j])

    return L_pos + L_neg - 2.0 * M_cross


# ── genetic algorithm ─────────────────────────────────────────────────────────

def genetic_algorithm(r_src, z_src, Icoil, zmin, zmax, rf, zf,
                      pop_size=100, max_gen=20, target=0.05,
                      p_cross=0.8, p_mut=0.02, alien_frac=0.10,
                      n_keep=10, mirror_sign=-1, seed=42):
    """
    Optimize binary M_base for uniform |Br| in field region.

    mirror_sign : -1 = anti-Helmholtz, +1 = Helmholtz.
    Stops when uniformity <= target or max_gen reached.
    Returns best_M, best_score, history, top_n list of (score, M_base).
    """
    rng      = np.random.default_rng(seed)
    shape    = (len(z_src), len(r_src))
    n_gene   = shape[0] * shape[1]
    n_aliens = max(1, int(round(pop_size * alien_frac)))

    pop  = rng.integers(0, 2, size=(pop_size, n_gene), dtype=np.int8)
    fits = np.full(pop_size, np.inf)

    best_M     = None
    best_score = np.inf
    history    = []
    seen       = {}           # bytes(ind) -> score, for top-n deduplication

    mode_label = "anti-Helmholtz" if mirror_sign == -1 else "Helmholtz"
    print(f"GA start | mode={mode_label} | pop={pop_size} | max_gen={max_gen} | "
          f"target={target*100:.0f}% | aliens={n_aliens}/gen | keep top {n_keep}")
    print(f"Genome size: {n_gene} bits  ({shape[0]} z × {shape[1]} r)")
    print("-" * 65)

    for gen in range(max_gen):

        for i, ind in enumerate(pop):
            fits[i] = evaluate_M(ind.reshape(shape), r_src, z_src,
                                  Icoil, zmin, zmax, rf, zf,
                                  mirror_sign=mirror_sign)
            # register in seen dict (keep best score per unique genome)
            key = ind.tobytes()
            if key not in seen or fits[i] < seen[key][0]:
                seen[key] = (fits[i], ind.reshape(shape).copy())

        idx_best = int(np.argmin(fits))
        if fits[idx_best] < best_score:
            best_score = fits[idx_best]
            best_M     = pop[idx_best].reshape(shape).copy()

        history.append(best_score)
        active = pop[idx_best].sum()
        print(f"Gen {gen+1:3d}/{max_gen} | "
              f"best={best_score*100:6.2f}%  "
              f"mean={np.mean(fits[fits < np.inf])*100:6.2f}%  "
              f"active coils={active}  unique seen={len(seen)}")

        if best_score <= target:
            print(f"\nTarget {target*100:.0f}% uniformity reached at gen {gen+1}.")
            break

        # ── selection (tournament k=3) ────────────────────────────────────
        def tournament(k=3):
            idx = rng.choice(pop_size, k, replace=False)
            return pop[idx[np.argmin(fits[idx])]].copy()

        new_pop = [pop[idx_best].copy()]

        slots = pop_size - n_aliens
        while len(new_pop) < slots:
            p1 = tournament()
            p2 = tournament()
            if rng.random() < p_cross:
                pt = int(rng.integers(1, n_gene))
                c1 = np.concatenate([p1[:pt], p2[pt:]])
                c2 = np.concatenate([p2[:pt], p1[pt:]])
            else:
                c1, c2 = p1.copy(), p2.copy()
            for child in (c1, c2):
                flip = rng.random(n_gene) < p_mut
                child[flip] ^= 1
                new_pop.append(child)
                if len(new_pop) >= slots:
                    break

        aliens = rng.integers(0, 2, size=(n_aliens, n_gene), dtype=np.int8)
        new_pop.extend(list(aliens))
        pop = np.array(new_pop[:pop_size], dtype=np.int8)

    if best_score > target:
        print(f"\nMax generations reached. Best uniformity: {best_score*100:.2f}%")

    # build top-n list from all unique seen configurations
    all_seen = sorted(seen.values(), key=lambda x: x[0])
    top_n    = all_seen[:n_keep]

    return best_M, best_score, history, top_n


# ── file saving ───────────────────────────────────────────────────────────────

def save_configuration(rank, score, M_base, r_src, z_src, Icoil,
                       zmin, zmax, wire_radius, out_dir):
    """Save Rg CSV, Zg CSV, and inductance TXT for one configuration."""
    tag = f"config_{rank:02d}"

    # full geometry active positions
    Rg_full, Zg_full, M_full, _ = build_geometry(M_base, r_src, z_src,
                                                   Icoil, zmin, zmax)
    sel     = M_full.astype(bool)
    R_act   = Rg_full[sel]
    Z_act   = Zg_full[sel]

    np.savetxt(os.path.join(out_dir, f"{tag}_Rg.csv"), R_act,
               delimiter=",", header="R [m]", comments="")
    np.savetxt(os.path.join(out_dir, f"{tag}_Zg.csv"), Z_act,
               delimiter=",", header="Z [m]", comments="")

    # inductance of central AH unit
    L = central_coil_inductance(M_base, r_src, z_src, zmin, zmax, wire_radius)

    txt_path = os.path.join(out_dir, f"{tag}_inductance.txt")
    with open(txt_path, "w") as f:
        f.write(f"Configuration rank   : {rank}\n")
        f.write(f"Br uniformity        : {score*100:.4f} %\n")
        f.write(f"Active coils (half)  : {int(M_base.sum())}\n")
        f.write(f"Wire radius assumed  : {wire_radius*1e3:.2f} mm\n")
        f.write(f"\nCentral anti-Helmholtz unit inductance\n")
        f.write(f"  L_total = {L*1e6:.6f} uH\n")
        f.write(f"  L_total = {L:.6e} H\n")

    print(f"  [{tag}]  uniformity={score*100:.2f}%  "
          f"L_central={L*1e6:.3f} uH  "
          f"active={int(M_base.sum())}")


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    OUT_DIR = r"C:\Users\dsotn\Desktop\Work\07_ML for field"

    Icoil = 500.0
    rmin, rmax, dr = 0.05, 0.4, 0.0025
    zmin, zmax, dz = 0.05, 0.50, 0.0025

    r_src = np.arange(rmin, rmax + 0.5*dr, dr)
    zsym  = (zmax - zmin) / 2.0 + zmin
    z_src = np.arange(zmin, zsym + 0.01*dz, dz)
    wire_radius = dr / 2.0

    rf, zf = np.meshgrid(
        np.arange(0.15, 0.30, 5e-3),
        np.linspace(0, 0.03, 3),
    )

    # ── GA: anti-Helmholtz ───────────────────────────────────────────────────
    best_M, best_score, history, top10 = genetic_algorithm(
        r_src, z_src, Icoil, zmin, zmax, rf, zf,
        pop_size   = 200,
        max_gen    = 10,
        target     = 0.05,
        p_cross    = 0.50,
        p_mut      = 0.10,
        alien_frac = 0.10,
        n_keep     = 10,
        mirror_sign = -1,
        seed       = 42,
    )

    # ── save top-10 ──────────────────────────────────────────────────────────
    print(f"\nSaving top-10 to {OUT_DIR}")
    for rank, (score, M_base) in enumerate(top10, start=1):
        save_configuration(rank, score, M_base, r_src, z_src, Icoil,
                           zmin, zmax, wire_radius, OUT_DIR)

    # ── compute Br for +I and -I (same anti-Helmholtz geometry) ──────────────
    def get_field(M, I_sign):
        Rg, Zg, Mf, If = build_geometry(M, r_src, z_src, I_sign * Icoil,
                                         zmin, zmax, mirror_sign=-1)
        return coil_field(Rg, Zg, Mf, If, rf, zf)

    Br_pos, Bz_pos = get_field(best_M, +1)   # original current
    Br_neg, Bz_neg = get_field(best_M, -1)   # reversed current

    u_pos = uniformity(Br_pos)
    u_neg = uniformity(Br_neg)

    print("\n── Current direction comparison (same anti-Helmholtz M) ─────────")
    print(f"  +Icoil : uniformity = {u_pos*100:.4f}%")
    print(f"  -Icoil : uniformity = {u_neg*100:.4f}%")
    print(f"  Br_neg = -Br_pos ? max|Br_pos + Br_neg| = "
          f"{np.abs(Br_pos + Br_neg).max():.2e} T  (should be ~0)")

    # ── plot 1: GA convergence ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(range(1, len(history)+1), [h*100 for h in history], "o-", lw=2)
    ax.axhline(5.0, color="r", ls="--", label="5% target")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best uniformity  [%]")
    ax.set_title("GA convergence — anti-Helmholtz Br uniformity")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "08_GA_convergence.png"), dpi=150)
    plt.show()

    # ── plot 2: Br signed maps — top row +I, bottom row -I ───────────────────
    vmax = max(np.abs(Br_pos).max(), np.abs(Br_neg).max()) * 1e3

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # signed Br (shows polarity flip)
    for row, (Br, Bz, label, u) in enumerate([
        (Br_pos, Bz_pos, "+Icoil", u_pos),
        (Br_neg, Bz_neg, "-Icoil", u_neg),
    ]):
        cf = axes[row, 0].contourf(rf*100, zf*100, Br*1e3, 30,
                                    cmap="RdBu_r",
                                    vmin=-vmax, vmax=vmax)
        plt.colorbar(cf, ax=axes[row, 0], label="Br [mT]")
        axes[row, 0].set_xlabel("r [cm]"); axes[row, 0].set_ylabel("z [cm]")
        axes[row, 0].set_title(f"Br (signed) — {label}  |  uniformity={u*100:.2f}%")

        cf2 = axes[row, 1].contourf(rf*100, zf*100, np.abs(Br)*1e3, 30,
                                     cmap="plasma", vmin=0, vmax=vmax)
        plt.colorbar(cf2, ax=axes[row, 1], label="|Br| [mT]")
        axes[row, 1].set_xlabel("r [cm]"); axes[row, 1].set_ylabel("z [cm]")
        axes[row, 1].set_title(f"|Br| — {label}  |  uniformity={u*100:.2f}%")

    plt.suptitle("Anti-Helmholtz — Br for opposite current directions", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "08_Br_current_compare.png"), dpi=150)
    plt.show()

    # ── plot 3: best M layout ─────────────────────────────────────────────────
    Rg_h, Zg_h = np.meshgrid(r_src, z_src)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(Rg_h[best_M.astype(bool)],  Zg_h[best_M.astype(bool)],
               s=20, c="steelblue", label="active")
    ax.scatter(Rg_h[~best_M.astype(bool)], Zg_h[~best_M.astype(bool)],
               s=5,  c="lightgray",  label="empty")
    ax.set_xlabel("r [m]"); ax.set_ylabel("z [m]")
    ax.set_title(f"Best M (half cell) — uniformity {best_score*100:.2f}%")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "08_GA_best_M.png"), dpi=150)
    plt.show()

#%% Plot results

import pandas as pd

for i in range(9, 10):

    Rt = pd.read_csv(OUT_DIR + '\\' + 'config_0'+str(i)+'_Rg.csv').values
    Zt = pd.read_csv(OUT_DIR + '\\' + 'config_0'+str(i)+'_Zg.csv').values

    Rt = Rt[np.abs(Zt) < (zmax + 1e-3)]
    Zt = Zt[np.abs(Zt) < (zmax + 1e-3)]

    plt.scatter(Rt, Zt)

plt.show()
