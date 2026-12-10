# -*- coding: utf-8 -*-
"""
Dedicated Plotter for Job 2 (Finite-Field Vector Spin-ARPES + All 9 Ablations).
Reads /home/amsalda/Co3rd_Ta_S2/investigations/old_investigations_named_jobs/job2_ARPES_ablation_results/ and outputs PDFs into
/home/amsalda/Co3rd_Ta_S2/investigations/old_investigations_named_jobs/job2_ARPES_ablation_results/plots/.
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)  # canonical_params.py lives in the repository root
from canonical_params import T_PERP, V_COTA, TAG  # canonical t_perp / V_CoTa (canonical_params.py)

ROOT_DIR = Path(f"/home/amsalda/Co3rd_Ta_S2/investigations/old_investigations_named_jobs/job2_ARPES_ablation_results_{TAG}")

ABLATION_ORDER = [
    ("full",        rf"Canonical Model ($V_{{\mathrm{{CoTa}}}}={V_COTA:g}$, $t_\perp={T_PERP:g}$)"),
    ("no_SOC",      r"No Ising SOC ($\lambda_{\mathrm{soc}} = 0$)"),
    ("no_t2_t3",    r"No NNN/NNNN ($t_2 = t_3 = 0$)"),
    ("no_t_inter",  r"No Bilayer Hop ($t_\perp = 0$)"),
    ("no_V_CoTa",   r"No Co-Ta Hyb ($V_{\mathrm{CoTa}} = 0$)"),
    ("no_J_Co",     r"No Co Kondo ($J_{\mathrm{Co}} = 0$, $J_{\mathrm{CoTa}}$ kept)"),
    ("no_Co_block", r"Pure Ta + Kondo ($t_{\mathrm{Co}}=J_{\mathrm{Co}}=V_{\mathrm{CoTa}}=0$)"),
    ("weak_J_CoTa", r"Weak Kondo ($J_{\mathrm{CoTa}} = 1\,J_{\mathrm{Co}}$)"),
    ("no_J_CoTa",   r"No Ta Kondo ($J_{\mathrm{CoTa}} = 0$)"),
]

SNAP_ORDER = [
    ("h0_ref",    r"$h_0 = 0\ \mathrm{T}$ (Pristine 3Q)"),
    ("h40_th0",   r"$h_0 = 40\ \mathrm{T},\ \theta = 0^\circ$ (AMR Trough)"),
    ("h40_th42",  r"$h_0 = 40\ \mathrm{T},\ \theta = 42^\circ$ (AMR Ripple R2)"),
    ("h40_th130", r"$h_0 = 40\ \mathrm{T},\ \theta = 130^\circ$ (AMR Main Peak)"),
]

CUT_COLORS = {"0": "#FFD700", "60": "#00FFFF", "120": "#00FF00"}


def compute_pol(S_arr, A_arr, rel_thresh):
    amax = float(np.max(A_arr))
    pol = np.zeros_like(S_arr, dtype=float)
    if amax <= 1e-18:
        return pol, 0.0
    mask = A_arr > (amax * rel_thresh)
    pol[mask] = S_arr[mask] / A_arr[mask]
    pmax = float(np.max(np.abs(pol[mask]))) if np.any(mask) else 0.0
    return pol, pmax


def adaptive_vlim(pmax, floor=0.05):
    """Symmetric colorbar limit for Sx/Sy: keeps machine-zero grey, reveals real Zeeman texture."""
    if pmax <= 1e-4:
        return floor
    return float(min(1.0, max(floor, np.ceil(pmax * 20.0) / 20.0)))


def load_npz(variant, snap_tag):
    p = ROOT_DIR / f"Job2_{variant}" / f"ARPES_{variant}_{snap_tag}.npz"
    if not p.exists():
        return None
    return np.load(p, allow_pickle=False)


def plot_2d_vector_spin_for_variant(save_path, variant, var_title):
    snaps = [(tag, lbl, load_npz(variant, tag)) for tag, lbl, in SNAP_ORDER]
    snaps = [(t, l, d) for t, l, d in snaps if d is not None]
    if not snaps:
        return

    n_rows = len(snaps)
    fig, axes = plt.subplots(n_rows, 4, figsize=(18.5, 4.3 * n_rows), squeeze=False)

    # Shared spectral weight vmax across all 4 snapshots of this variant
    vmax_A = max(float(np.max(d["A_2D"])) for _, _, d in snaps)

    for r_idx, (snap_tag, snap_lbl, d) in enumerate(snaps):
        kx, ky = d["kx_vals"], d["ky_vals"]
        KX, KY = np.meshgrid(kx, ky)
        A = d["A_2D"]
        Px, px_m = compute_pol(d["Sx_2D"], A, 0.10)
        Py, py_m = compute_pol(d["Sy_2D"], A, 0.10)
        Pz, pz_m = compute_pol(d["Sz_2D"], A, 0.10)

        # Col 0: A(k, E_F) + 3 cuts + field arrow
        ax = axes[r_idx, 0]
        im0 = ax.pcolormesh(KX, KY, A, shading="auto", cmap="magma", vmin=0, vmax=vmax_A, rasterized=True)
        for dk in ("0", "60", "120"):
            ax.plot(d[f"k_path_x_{dk}"], d[f"k_path_y_{dk}"], color=CUT_COLORS[dk],
                    linestyle="--", linewidth=1.6, alpha=0.9)
        h_t = float(d["h_tesla"])
        if h_t > 0.0:
            th_eff = np.deg2rad(float(d["theta_eff_deg"]))
            ax.annotate(
                "", xy=(1.7 * np.cos(th_eff), 1.7 * np.sin(th_eff)), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="->", color="white", lw=2.4)
            )
            ax.text(0.04, 0.05, r"$\vec{h}$ arrow", transform=ax.transAxes,
                    color="white", fontsize=8.5, fontweight="bold")
        ax.set_aspect("equal")
        ax.set_ylabel(f"{snap_lbl}\n$k_y$ ($1/a$)", fontsize=9.5, fontweight="bold")
        if r_idx == 0:
            ax.set_title(r"2D $A(\mathbf{k}, E_F)$", fontsize=11.5, fontweight="bold")
        if r_idx == n_rows - 1:
            ax.set_xlabel(r"$k_x$ ($1/a$)", fontsize=10)
        fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)

        # Col 1, 2, 3: Px, Py, Pz
        spin_specs = [
            (1, Px, px_m, adaptive_vlim(px_m), r"$S_x(\mathbf{k}, E_F)$"),
            (2, Py, py_m, adaptive_vlim(py_m), r"$S_y(\mathbf{k}, E_F)$"),
            (3, Pz, pz_m, 1.0,                 r"$S_z(\mathbf{k}, E_F)$"),
        ]
        for col_i, Parr, pm, vlim, c_title in spin_specs:
            ax = axes[r_idx, col_i]
            im = ax.pcolormesh(KX, KY, Parr, shading="auto", cmap="coolwarm",
                               vmin=-vlim, vmax=vlim, rasterized=True)
            ax.set_aspect("equal")
            ax.text(
                0.03, 0.96, f"max={pm:.3f}", transform=ax.transAxes,
                va="top", ha="left", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="gray", alpha=0.85)
            )
            if r_idx == 0:
                ax.set_title(c_title, fontsize=11.5, fontweight="bold")
            if r_idx == n_rows - 1:
                ax.set_xlabel(r"$k_x$ ($1/a$)", fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle(
        f"Job 2: 2D Vector Spin-ARPES vs. In-Plane Field — {var_title}\n"
        f"(Co Canting $\\chi=100$ + Electronic Zeeman; $S_x, S_y$ auto-scaled symmetrically to reveal Zeeman texture)",
        fontsize=13.5, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=240)
    plt.close()


def plot_1d_vector_spin_snapshot(save_path, variant, var_title, snap_tag, snap_lbl, d):
    k_dist = d["k_dist"]
    E_vals = d["E_vals"]
    K_DIST, E_GRID = np.meshgrid(k_dist, E_vals, indexing="ij")
    n_half = len(k_dist) // 2
    ticks = [k_dist[0], k_dist[n_half], k_dist[-1]]
    tlabels = [r"$K_{\mathrm{co}}$", r"$M_{\mathrm{co}}$", r"$K'_{\mathrm{co}}$"]

    vmax_A = max(float(np.max(d[f"A_{dk}"])) for dk in ("0", "60", "120"))

    fig, axes = plt.subplots(3, 4, figsize=(18.5, 11.5), sharex=True, sharey=True)

    for r_idx, dk in enumerate(("0", "60", "120")):
        A = d[f"A_{dk}"]
        Px, px_m = compute_pol(d[f"Sx_{dk}"], A, 0.05)
        Py, py_m = compute_pol(d[f"Sy_{dk}"], A, 0.05)
        Pz, pz_m = compute_pol(d[f"Sz_{dk}"], A, 0.05)

        ax0 = axes[r_idx, 0]
        im0 = ax0.pcolormesh(K_DIST, E_GRID, A, shading="auto", cmap="magma",
                             vmin=0, vmax=vmax_A, rasterized=True)
        ax0.axvline(k_dist[n_half], color="white", linestyle=":", linewidth=1.4, alpha=0.85)
        ax0.axhline(0.0, color="cyan", linestyle="--", linewidth=1.1, alpha=0.85)
        for sp in ax0.spines.values():
            sp.set_edgecolor(CUT_COLORS[dk])
            sp.set_linewidth(2.2)
        ax0.set_ylabel(f"${dk}^\\circ$ Cut\nEnergy (eV)", fontsize=10.5, fontweight="bold")
        if r_idx == 0:
            ax0.set_title(r"$A(k, E)$ Spectral Weight", fontsize=11.5, fontweight="bold")
        fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)

        for col_i, Parr, pm, vlim, c_title in [
            (1, Px, px_m, adaptive_vlim(px_m), r"$S_x(k, E)$ Polarization"),
            (2, Py, py_m, adaptive_vlim(py_m), r"$S_y(k, E)$ Polarization"),
            (3, Pz, pz_m, 1.0,                 r"$S_z(k, E)$ Polarization"),
        ]:
            ax = axes[r_idx, col_i]
            im = ax.pcolormesh(K_DIST, E_GRID, Parr, shading="auto", cmap="coolwarm",
                               vmin=-vlim, vmax=vlim, rasterized=True)
            ax.axvline(k_dist[n_half], color="black", linestyle=":", linewidth=1.4, alpha=0.8)
            ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.75)
            ax.text(
                0.03, 0.95, f"max={pm:.3f}", transform=ax.transAxes,
                va="top", ha="left", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="gray", alpha=0.85)
            )
            if r_idx == 0:
                ax.set_title(c_title, fontsize=11.5, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    for col_i in range(4):
        axes[2, col_i].set_xticks(ticks)
        axes[2, col_i].set_xticklabels(tlabels, fontsize=10.5, fontweight="bold")

    fig.suptitle(
        f"Job 2: 1D Superlattice Cuts & Vector Spin — {var_title} | {snap_lbl}\n"
        f"(Horizontal dashed line = Fermi level $E_F = 0$ eV)",
        fontsize=13.5, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(save_path, dpi=240)
    plt.close()


def plot_ablation_2d_grid(save_path, snap_tag, snap_lbl):
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 14.0), sharex=True, sharey=True)
    for ax, (var_key, var_title) in zip(axes.flatten(), ABLATION_ORDER):
        d = load_npz(var_key, snap_tag)
        if d is None:
            ax.text(0.5, 0.5, f"Missing: {var_key}", transform=ax.transAxes, ha="center", va="center")
            ax.set_title(var_title, fontsize=10.5, fontweight="bold")
            continue
        KX, KY = np.meshgrid(d["kx_vals"], d["ky_vals"])
        im = ax.pcolormesh(KX, KY, d["A_2D"], shading="auto", cmap="magma", rasterized=True)
        for dk in ("0", "60", "120"):
            ax.plot(d[f"k_path_x_{dk}"], d[f"k_path_y_{dk}"], color=CUT_COLORS[dk],
                    linestyle="--", linewidth=1.4, alpha=0.85)
        ax.set_aspect("equal")
        ax.set_title(var_title, fontsize=10.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    for ax in axes[2, :]:
        ax.set_xlabel(r"$k_x$ ($1/a$)", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$k_y$ ($1/a$)", fontsize=11)

    fig.suptitle(
        f"Job 2 Hamiltonian Ablation Grid: 2D Fermi Surface $A(\\mathbf{{k}}, E_F)$ | {snap_lbl}",
        fontsize=14, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=240)
    plt.close()


def plot_ablation_1d_double_vhs_master(save_path):
    """9 rows (ablations) x 6 cols (0, 60, 120 deg at h=0T vs h=40T, 130 deg)."""
    fig, axes = plt.subplots(9, 6, figsize=(20.0, 23.0), sharex=True, sharey=True)
    col_specs = [
        ("h0_ref",    "0",   r"$h=0$ | $0^\circ$"),
        ("h0_ref",    "60",  r"$h=0$ | $60^\circ$"),
        ("h0_ref",    "120", r"$h=0$ | $120^\circ$"),
        ("h40_th130", "0",   r"$40\,$T ($130^\circ$) | $0^\circ$"),
        ("h40_th130", "60",  r"$40\,$T ($130^\circ$) | $60^\circ$"),
        ("h40_th130", "120", r"$40\,$T ($130^\circ$) | $120^\circ$"),
    ]

    ticks, tlabels = None, [r"$K$", r"$M$", r"$K'$"]
    for r_idx, (var_key, var_title) in enumerate(ABLATION_ORDER):
        d_cache = {
            "h0_ref": load_npz(var_key, "h0_ref"),
            "h40_th130": load_npz(var_key, "h40_th130"),
        }
        valid_ds = [v for v in d_cache.values() if v is not None]
        if not valid_ds:
            continue
        vmax_row = max(float(np.max(dd[f"A_{dk}"])) for dd in valid_ds for dk in ("0", "60", "120"))

        for c_idx, (stag, dk, c_title) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            d = d_cache[stag]
            if d is None:
                continue
            k_dist, E_vals = d["k_dist"], d["E_vals"]
            K_DIST, E_GRID = np.meshgrid(k_dist, E_vals, indexing="ij")
            n_half = len(k_dist) // 2
            ticks = [k_dist[0], k_dist[n_half], k_dist[-1]]

            ax.pcolormesh(K_DIST, E_GRID, d[f"A_{dk}"], shading="auto", cmap="magma",
                          vmin=0, vmax=vmax_row, rasterized=True)
            ax.axvline(k_dist[n_half], color="white", linestyle=":", linewidth=1.1, alpha=0.8)
            ax.axhline(0.0, color="cyan", linestyle="--", linewidth=0.9, alpha=0.8)
            for sp in ax.spines.values():
                sp.set_edgecolor(CUT_COLORS[dk])
                sp.set_linewidth(1.8)
            if r_idx == 0:
                ax.set_title(c_title, fontsize=10.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{var_key}\nE (eV)", fontsize=9.5, fontweight="bold")

    if ticks is not None:
        for c_idx in range(6):
            axes[8, c_idx].set_xticks(ticks)
            axes[8, c_idx].set_xticklabels(tlabels, fontsize=10, fontweight="bold")

    fig.suptitle(
        "Job 2 Master Ablation Comparison: 1D Double-vHs Cuts at $h=0$ T (Cols 1-3) vs. AMR Main Peak $h=40$ T, $\\theta=130^\\circ$ (Cols 4-6)",
        fontsize=14, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(save_path, dpi=220)
    plt.close()


def plot_bridge_full_model(save_path):
    """Flagship ARPES-to-AMR Bridge Figure for the full model across all 4 field snapshots + M_co EDCs."""
    snaps = [(tag, lbl, load_npz("full", tag)) for tag, lbl in SNAP_ORDER]
    snaps = [(t, l, d) for t, l, d in snaps if d is not None]
    if not snaps:
        return

    fig, axes = plt.subplots(len(snaps), 4, figsize=(18.0, 3.6 * len(snaps)), squeeze=False)
    vmax_all = max(float(np.max(d[f"A_{dk}"])) for _, _, d in snaps for dk in ("0", "60", "120"))

    for r_idx, (stag, slbl, d) in enumerate(snaps):
        k_dist, E_vals = d["k_dist"], d["E_vals"]
        K_DIST, E_GRID = np.meshgrid(k_dist, E_vals, indexing="ij")
        n_half = len(k_dist) // 2
        ticks = [k_dist[0], k_dist[n_half], k_dist[-1]]

        for c_idx, dk in enumerate(("0", "60", "120")):
            ax = axes[r_idx, c_idx]
            im = ax.pcolormesh(K_DIST, E_GRID, d[f"A_{dk}"], shading="auto", cmap="magma",
                               vmin=0, vmax=vmax_all, rasterized=True)
            ax.axvline(k_dist[n_half], color="white", linestyle=":", linewidth=1.4, alpha=0.85)
            ax.axhline(0.0, color="cyan", linestyle="--", linewidth=1.2, alpha=0.9)
            for sp in ax.spines.values():
                sp.set_edgecolor(CUT_COLORS[dk])
                sp.set_linewidth(2.2)
            if r_idx == 0:
                ax.set_title(f"${dk}^\\circ$ Cut ($K_{{co}}-M_{{co}}-K'_{{co}}$)", fontsize=11.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{slbl}\nEnergy (eV)", fontsize=9.5, fontweight="bold")
            else:
                ax.set_yticklabels([])
            ax.set_xticks(ticks)
            if r_idx == len(snaps) - 1:
                ax.set_xticklabels([r"$K_{\mathrm{co}}$", r"$M_{\mathrm{co}}$", r"$K'_{\mathrm{co}}$"],
                                   fontsize=10.5, fontweight="bold")
            else:
                ax.set_xticklabels([])

        # Col 3: Energy Distribution Curve (EDC) directly at M_co for all 3 cuts
        ax_edc = axes[r_idx, 3]
        for dk, col_line in [("0", "#CC9900"), ("60", "#0099AA"), ("120", "#228B22")]:
            edc = d[f"A_{dk}"][n_half, :]
            ax_edc.plot(edc, E_vals, color=col_line, linewidth=2.0, label=f"${dk}^\\circ$ $M_{{co}}$")
        ax_edc.axhline(0.0, color="red", linestyle="--", linewidth=1.2, label=r"$E_F = 0$")
        ax_edc.set_ylim(E_vals[0], E_vals[-1])
        ax_edc.grid(True, linestyle=":", alpha=0.7)
        if r_idx == 0:
            ax_edc.set_title(r"EDC Right at $M_{\mathrm{co}}$", fontsize=11.5, fontweight="bold")
            ax_edc.legend(loc="lower right", fontsize=8.5)
        if r_idx == len(snaps) - 1:
            ax_edc.set_xlabel(r"$A(M_{\mathrm{co}}, E)$", fontsize=10.5)

    fig.suptitle(
        "ARPES-to-AMR Bridge (Full Model): Double-vHs Band Evolution Across the AMR Cycle ($E_F = 0$ Marked)",
        fontsize=14, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=240)
    plt.close()


def main():
    if not ROOT_DIR.exists():
        raise FileNotFoundError(f"Job 2 results directory not found: {ROOT_DIR}")

    dir_2d = ROOT_DIR / "plots" / "2D_vector_spin"
    dir_1d = ROOT_DIR / "plots" / "1D_vector_spin"
    dir_sum = ROOT_DIR / "plots" / "ablation_summaries"
    for d in (dir_2d, dir_1d, dir_sum):
        d.mkdir(parents=True, exist_ok=True)

    summary_csv_rows = []

    for var_key, var_title in ABLATION_ORDER:
        print(f"Plotting Job 2 variant: {var_key}", flush=True)
        # 1. 2D Vector Spin-ARPES (4 snapshots x 4 channels)
        plot_2d_vector_spin_for_variant(dir_2d / f"2D_VecSpin_{var_key}.pdf", var_key, var_title)

        # 2. 1D Vector Spin-ARPES (all 4 snapshots for full; h0_ref & h40_th130 for ablations)
        target_snaps = SNAP_ORDER if var_key == "full" else [SNAP_ORDER[0], SNAP_ORDER[3]]
        for stag, slbl in SNAP_ORDER:
            d = load_npz(var_key, stag)
            if d is None:
                continue
            _, px_m = compute_pol(d["Sx_2D"], d["A_2D"], 0.10)
            _, py_m = compute_pol(d["Sy_2D"], d["A_2D"], 0.10)
            _, pz_m = compute_pol(d["Sz_2D"], d["A_2D"], 0.10)
            summary_csv_rows.append({
                "variant": var_key, "snapshot": stag,
                "h_tesla": float(d["h_tesla"]), "theta_deg": float(d["theta_deg"]),
                "max_A_2D": round(float(np.max(d["A_2D"])), 3),
                "max_Px_2D": round(px_m, 5),
                "max_Py_2D": round(py_m, 5),
                "max_Pz_2D": round(pz_m, 5),
            })
            if (stag, slbl) in target_snaps:
                plot_1d_vector_spin_snapshot(
                    dir_1d / f"1D_VecSpin_{var_key}_{stag}.pdf",
                    var_key, var_title, stag, slbl, d
                )

    # 3. Cross-Ablation Summary Grids & Flagship Bridge Figure
    print("Generating cross-ablation ARPES summary grids & bridge figure...", flush=True)
    plot_ablation_2d_grid(dir_sum / "Ablation_2D_FS_Grid_h0_ref.pdf", "h0_ref", SNAP_ORDER[0][1])
    plot_ablation_2d_grid(dir_sum / "Ablation_2D_FS_Grid_h40_th130.pdf", "h40_th130", SNAP_ORDER[3][1])
    plot_ablation_1d_double_vhs_master(dir_sum / "Ablation_1D_DoubleVHS_Grid_h0_vs_130deg.pdf")
    plot_bridge_full_model(dir_sum / "Bridge_FullModel_ARPES_to_AMR.pdf")

    if summary_csv_rows:
        csv_path = dir_sum / "job2_ARPES_spin_summary.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_csv_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_csv_rows)
        print(f"Saved summary table: {csv_path}", flush=True)

    print("\nJob 2 ARPES plotting complete!", flush=True)


if __name__ == "__main__":
    main()
