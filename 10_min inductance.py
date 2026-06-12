# -*- coding: utf-8 -*-
"""
Created on Wed Jun 04 2026

@author: dsotn

─── CHANGELOG ──────────────────────────────────────────────────────────────────
v10 vs v09 — two-stage GA minimising both uniformity and inductance
  • genetic_algorithm() replaced with two-stage selection:
      Stage 1 — evaluate all pop_size individuals for Br uniformity;
                keep top n_quality (best field quality, default 100).
      Stage 2 — compute inductance for the n_quality pool;
                keep top n_parents (lowest inductance) as breeding parents.
      Reproduce — crossover + mutation of parents; n_aliens immigrants/gen.
    Signature now includes wire_radius (needed for Stage 2 inductance).
    Returns (best_M, best_score, history_u, history_L, top_n)
      where history_L tracks best parent inductance per generation.
  • central_coil_inductance(): added early-return guard for sel.sum() == 0.
  • save_configuration(): signature extended with inductance argument;
    output file renamed from _inductance.txt to _summary.txt.
  • Demo: added Pareto scatter plot (Br uniformity vs inductance for top-10).
  • Convergence plot: dual-axis — uniformity (left) + min inductance of parents (right).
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

def expand_geometry(M_base, r_src, z_src, Icoil, zmin, zmax, mirror_sign=-1):
    """
    Deterministic geometry from a given M_base (Nz_half × Nr).
    Same symmetry as 06_Antihelmholtz symmetric: same radial pattern at z and 2*zsym-z.
    Returns Rg, Zg, M, I ready for coil_field.
    """
    zsym      = (zmax - zmin) / 2.0 + zmin
    distCoils = 2 * zmin
    hCoil     = zmax - zmin

    Rg, Zg = np.meshgrid(r_src, z_src)

    # Add symmetry of coils
    Rg = np.append(Rg, Rg, axis=0)
    Zg = np.append(Zg, 2 * zsym - Zg, axis=0)
    M  = np.append(M_base, M_base, axis=0)

    # 5 anti-Helmholtz pairs stacked along z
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
    M = np.tile(M, (5, 1))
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

    if sel.sum() == 0:
        return 0.0

    R_p = np.concatenate([Rg_h[sel], Rg_h[sel]])
    Z_p = np.concatenate([Zg_h[sel], 2*zsym - Zg_h[sel]])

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
    L_neg   = group_inductance(R_n, Z_n)

    M_cross = 0.0
    for i in range(N):
        for j in range(N):
            M_cross += neumann_mutual(R_p[i], Z_p[i], R_n[j], Z_n[j])

    return L_pos + L_neg - 2.0 * M_cross


# ── two-stage GA ──────────────────────────────────────────────────────────────

def genetic_algorithm(r_src, z_src, Icoil, zmin, zmax, rf, zf, wire_radius,
                      pop_size=200, max_gen=20, target=0.05,
                      n_quality=100, n_parents=50,
                      p_cross=0.8, p_mut=0.05, alien_frac=0.10,
                      n_keep=10, mirror_sign=-1, seed=42):
    """
    Two-stage selection GA minimising Br non-uniformity and inductance.

    Each generation:
      Stage 1 — evaluate all pop_size individuals for Br uniformity;
                keep top n_quality (best field quality).
      Stage 2 — compute inductance for the n_quality quality pool;
                keep top n_parents with minimum inductance as parents.
      Reproduce — crossover + mutation of parents fills next generation;
                  n_aliens random immigrants added each generation.

    Returns best_M, best_score, history_u, history_L,
            top_n list of (uniformity, inductance, M_base).
    """
    rng     = np.random.default_rng(seed)
    shape   = (len(z_src), len(r_src))
    n_gene  = shape[0] * shape[1]
    n_aliens = max(1, int(round(pop_size * alien_frac)))

    # Initial population: random binary M_base (file-06 approach)
    pop = [rng.integers(0, 2, size=shape, dtype=np.int8) for _ in range(pop_size)]

    best_M     = None
    best_score = np.inf
    history_u  = []          # best uniformity per generation
    history_L  = []          # best inductance among parents per generation
    seen       = {}          # bytes(M) -> (uniformity, inductance, M_base)

    mode_label = "anti-Helmholtz" if mirror_sign == -1 else "Helmholtz"
    print(f"GA start | mode={mode_label} | pop={pop_size} | max_gen={max_gen} | "
          f"target={target*100:.1f}%")
    print(f"Selection: top {n_quality} by uniformity → top {n_parents} by min inductance")
    print(f"Crossover p={p_cross}  mutation p={p_mut}  aliens={n_aliens}/gen")
    print(f"Genome: {shape[0]} z × {shape[1]} r = {n_gene} bits")
    print("-" * 70)

    for gen in range(max_gen):

        # ── Stage 1: evaluate uniformity for all individuals ─────────────────
        results = []   # list of (uniformity, M_base)
        for M_base in pop:
            if M_base.sum() == 0:
                results.append((np.inf, M_base))
                continue
            Rg, Zg, M, I = expand_geometry(M_base, r_src, z_src,
                                            Icoil, zmin, zmax, mirror_sign)
            Br, _ = coil_field(Rg, Zg, M, I, rf, zf)
            u = uniformity(Br)
            results.append((u, M_base.copy()))

        results.sort(key=lambda x: x[0])
        quality_pool = results[:n_quality]   # top n_quality by uniformity

        if quality_pool[0][0] < best_score:
            best_score = quality_pool[0][0]
            best_M     = quality_pool[0][1].copy()

        # ── Stage 2: compute inductance for quality pool, keep n_parents ─────
        quality_with_L = []
        for u, M_base in quality_pool:
            L = central_coil_inductance(M_base, r_src, z_src,
                                        zmin, zmax, wire_radius)
            quality_with_L.append((u, L, M_base.copy()))
            key = M_base.tobytes()
            if key not in seen or u < seen[key][0]:
                seen[key] = (u, L, M_base.copy())

        quality_with_L.sort(key=lambda x: x[1])   # sort by inductance (ascending)
        parents = quality_with_L[:n_parents]        # lowest inductance

        best_L = parents[0][1]
        history_u.append(best_score)
        history_L.append(best_L)

        valid_u = [r[0] for r in results if r[0] < np.inf]
        mean_u  = np.mean(valid_u) if valid_u else np.inf
        active  = int(best_M.sum()) if best_M is not None else 0
        print(f"Gen {gen+1:3d}/{max_gen} | "
              f"best_u={best_score*100:6.2f}%  mean_u={mean_u*100:6.2f}%  "
              f"best_L={best_L*1e6:7.3f} uH  active={active}")

        if best_score <= target:
            print(f"\nTarget {target*100:.1f}% uniformity reached at gen {gen+1}.")
            break

        # ── Reproduce ────────────────────────────────────────────────────────
        parent_genomes = [p[2].flatten() for p in parents]
        new_pop = [p[2].copy() for p in parents]   # elitism: carry parents over

        while len(new_pop) < pop_size - n_aliens:
            idx1, idx2 = rng.choice(n_parents, 2, replace=False)
            p1 = parent_genomes[idx1].copy()
            p2 = parent_genomes[idx2].copy()
            if rng.random() < p_cross:
                pt = int(rng.integers(1, n_gene))
                c1 = np.concatenate([p1[:pt], p2[pt:]])
                c2 = np.concatenate([p2[:pt], p1[pt:]])
            else:
                c1, c2 = p1.copy(), p2.copy()
            for child in (c1, c2):
                flip = rng.random(n_gene) < p_mut
                child[flip] ^= 1
                new_pop.append(child.reshape(shape).astype(np.int8))
                if len(new_pop) >= pop_size - n_aliens:
                    break

        for _ in range(n_aliens):
            new_pop.append(rng.integers(0, 2, size=shape, dtype=np.int8))

        pop = new_pop[:pop_size]

    if best_score > target:
        print(f"\nMax generations reached. Best uniformity: {best_score*100:.2f}%")

    all_seen = sorted(seen.values(), key=lambda x: x[0])   # sort by uniformity
    top_n    = all_seen[:n_keep]

    return best_M, best_score, history_u, history_L, top_n


# ── file saving ───────────────────────────────────────────────────────────────

def save_configuration(rank, uniformity_score, inductance, M_base,
                       r_src, z_src, Icoil, zmin, zmax, wire_radius, out_dir):
    """Save Rg CSV, Zg CSV, and summary TXT for one configuration."""
    tag = f"config_{rank:02d}"

    Rg_full, Zg_full, M_full, _ = expand_geometry(M_base, r_src, z_src,
                                                    Icoil, zmin, zmax)
    sel   = M_full.astype(bool)
    R_act = Rg_full[sel]
    Z_act = Zg_full[sel]

    np.savetxt(os.path.join(out_dir, f"{tag}_Rg.csv"), R_act,
               delimiter=",", header="R [m]", comments="")
    np.savetxt(os.path.join(out_dir, f"{tag}_Zg.csv"), Z_act,
               delimiter=",", header="Z [m]", comments="")

    txt_path = os.path.join(out_dir, f"{tag}_summary.txt")
    with open(txt_path, "w") as f:
        f.write(f"Configuration rank   : {rank}\n")
        f.write(f"Br uniformity        : {uniformity_score*100:.4f} %\n")
        f.write(f"Active coils (half)  : {int(M_base.sum())}\n")
        f.write(f"Wire radius assumed  : {wire_radius*1e3:.2f} mm\n")
        f.write(f"\nCentral anti-Helmholtz unit inductance\n")
        f.write(f"  L_total = {inductance*1e6:.6f} uH\n")
        f.write(f"  L_total = {inductance:.6e} H\n")

    print(f"  [{tag}]  uniformity={uniformity_score*100:.2f}%  "
          f"L={inductance*1e6:.3f} uH  "
          f"active={int(M_base.sum())}")


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    import matplotlib.pyplot as plt

    OUT_DIR = r"C:\Users\dsotn\Desktop\Work\07_ML for field"

    Icoil = 500.0
    rmin, rmax, dr = 0.05, 0.4, 0.025
    zmin, zmax, dz = 0.05, 0.1, 0.0025

    r_src = np.arange(rmin, rmax + 0.5*dr, dr)
    zsym  = (zmax - zmin) / 2.0 + zmin
    z_src = np.arange(zmin, zsym + 0.01*dz, dz)
    wire_radius = dr / 2.0

    rf, zf = np.meshgrid(
        np.arange(0.15, 0.30, 5e-3),
        np.linspace(0, 0.03, 3),
    )

    # ── GA: anti-Helmholtz, two-stage selection ──────────────────────────────
    best_M, best_score, history_u, history_L, top10 = genetic_algorithm(
        r_src, z_src, Icoil, zmin, zmax, rf, zf, wire_radius,
        pop_size    = 200,
        max_gen     = 30,
        target      = 0.005,
        n_quality   = 100,
        n_parents   = 50,
        p_cross     = 0.80,
        p_mut       = 0.05,
        alien_frac  = 0.10,
        n_keep      = 10,
        mirror_sign = -1,
        seed        = 42,
    )

    # ── save top-10 ──────────────────────────────────────────────────────────
    print(f"\nSaving top-10 to {OUT_DIR}")
    for rank, (u, L, M_base) in enumerate(top10, start=1):
        save_configuration(rank, u, L, M_base, r_src, z_src, Icoil,
                           zmin, zmax, wire_radius, OUT_DIR)

    # ── compute Br for +I and -I (same anti-Helmholtz geometry) ──────────────
    def get_field(M_base, I_sign):
        Rg, Zg, Mf, If = expand_geometry(M_base, r_src, z_src,
                                          I_sign * Icoil, zmin, zmax, mirror_sign=-1)
        return coil_field(Rg, Zg, Mf, If, rf, zf)

    Br_pos, Bz_pos = get_field(best_M, +1)
    Br_neg, Bz_neg = get_field(best_M, -1)

    u_pos = uniformity(Br_pos)
    u_neg = uniformity(Br_neg)

    print("\n── Current direction comparison (same anti-Helmholtz M) ─────────")
    print(f"  +Icoil : uniformity = {u_pos*100:.4f}%")
    print(f"  -Icoil : uniformity = {u_neg*100:.4f}%")
    print(f"  Br_neg = -Br_pos ? max|Br_pos + Br_neg| = "
          f"{np.abs(Br_pos + Br_neg).max():.2e} T  (should be ~0)")

    # ── plot 1: GA convergence — uniformity and inductance ───────────────────
    fig, ax1 = plt.subplots(figsize=(8, 4))
    color_u = "steelblue"
    color_L = "darkorange"
    gens = range(1, len(history_u) + 1)

    ax1.plot(gens, [h*100 for h in history_u], "o-", color=color_u, lw=2, label="Best uniformity")
    ax1.axhline(0.5, color=color_u, ls="--", alpha=0.5, label="0.5% target")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Best uniformity [%]", color=color_u)
    ax1.tick_params(axis="y", labelcolor=color_u)

    ax2 = ax1.twinx()
    ax2.plot(gens, [h*1e6 for h in history_L], "s--", color=color_L, lw=2, label="Min inductance (parents)")
    ax2.set_ylabel("Min inductance of parents [μH]", color=color_L)
    ax2.tick_params(axis="y", labelcolor=color_L)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    ax1.set_title("GA convergence — uniformity + inductance (two-stage selection)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "10_GA_convergence.png"), dpi=150)
    plt.show()

    # ── plot 2: Br signed maps — top row +I, bottom row -I ───────────────────
    vmax = max(np.abs(Br_pos).max(), np.abs(Br_neg).max()) * 1e3

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for row, (Br, Bz, label, u) in enumerate([
        (Br_pos, Bz_pos, "+Icoil", u_pos),
        (Br_neg, Bz_neg, "-Icoil", u_neg),
    ]):
        cf = axes[row, 0].contourf(rf*100, zf*100, Br*1e3, 30,
                                    cmap="RdBu_r", vmin=-vmax, vmax=vmax)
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
    plt.savefig(os.path.join(OUT_DIR, "10_Br_current_compare.png"), dpi=150)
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
    plt.savefig(os.path.join(OUT_DIR, "10_GA_best_M.png"), dpi=150)
    plt.show()

    # ── plot 4: Pareto scatter — top-10 uniformity vs inductance ─────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    us = [t[0]*100 for t in top10]
    Ls = [t[1]*1e6 for t in top10]
    ax.scatter(us, Ls, s=60, c="steelblue", zorder=5)
    for i, (u_i, L_i) in enumerate(zip(us, Ls)):
        ax.annotate(f"{i+1}", (u_i, L_i), textcoords="offset points",
                    xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Br uniformity [%]")
    ax.set_ylabel("Inductance [μH]")
    ax.set_title("Top-10 configurations — uniformity vs inductance")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "10_Pareto.png"), dpi=150)
    plt.show()

#%% Plot results

import pandas as pd

for i in range(1, 2):

    Rt = pd.read_csv(OUT_DIR + '\\' + 'config_0'+str(i)+'_Rg.csv').values
    Zt = pd.read_csv(OUT_DIR + '\\' + 'config_0'+str(i)+'_Zg.csv').values

    Rt = Rt[(Zt > 0) & (Zt < (zmax + 1e-3))]
    Zt = Zt[(Zt > 0) & (Zt < (zmax + 1e-3))]

    plt.scatter(Rt, Zt)

plt.show()
