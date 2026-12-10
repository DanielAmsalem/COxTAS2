# -*- coding: utf-8 -*-
"""
Phase 1 & Phase 2A Windowed 4-Peak Analysis Script:
Tracks the 4 distinct AMR_xx peaks in the [0, 180) fundamental period using
fixed, non-overlapping angular windows:
  - Peak M  (Main 2-fold peak) : [95, 165] deg  (raw sim frame)
  - Peak R1 (Ripple 1)         : [-15, 25] deg  (wraps cleanly across 0/180 deg)
  - Peak R2 (Ripple 2)         : [25, 60]  deg
  - Peak R3 (Ripple 3)         : [60, 95]  deg

Generates:
  1. Per-(folder, chi): 4-window verification plot, 4-panel peak position/amplitude vs. phi,
     conductivity tensor invariant decomposition (sigma_0, sigma_1, sigma_2, sigma_xy_anti),
     and Fourier harmonic spectra.
  2. Cross-run (vs. chi or chi*h0): 4-panel peak position vs. chi and 4-panel peak amplitude
     (and DOS(E_F) when available) vs. chi for phi = 0, 45, 90 deg, plus clean CSV tables.
"""
import os
import sys
import re
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from canonical_params import T_PERP, V_COTA, TAG  # canonical t_perp / V_CoTa (canonical_params.py)
from collections import defaultdict

try:
    from scipy.interpolate import CubicSpline
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("[Warning] SciPy not found; using linear interpolation.", flush=True)


# =============================================================================
# CONFIGURATION
# =============================================================================
TARGET_PHIS_DISCRETE = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
PHI_CONT_GRID = np.linspace(0.0, 90.0, 91)  # 1-degree exact tensor rotation grid
MAX_HARMONIC = 12
L_DEFAULT = 30
J_MULT_DEFAULT = 10

# Set to 0.0 to match the raw simulation angles in your annotated figure (green ~126, red ~140).
# Set to -90.0 to match the experimental offset in plot_zfAMR.py (windows shift automatically).
THETA_OFFSET_DEG = 0.0

# Fixed non-overlapping windows in RAW simulation coordinates (THETA_OFFSET_DEG = 0):
# Format: (key, display_name, center_raw_deg, half_width_deg, shade_color)
PEAK_WINDOWS_RAW = [
    ("M",  "Main Peak (M)",  130.0, 35.0, "#ffd699"),  # [95, 165]
    ("R1", "Ripple 1 (R1)",    5.0, 20.0, "#cce5ff"),  # [-15, 25] (wraps across 0/180)
    ("R2", "Ripple 2 (R2)",   42.5, 17.5, "#d4edda"),  # [25, 60]
    ("R3", "Ripple 3 (R3)",   77.5, 17.5, "#f8d7da"),  # [60, 95]
]

FOLDER_PATTERN = re.compile(
    r"^no_sat_Under90_JointModel_Transport_T0_Canted_(symmetric_3Q|broken_3Q)_eta(\d+(?:\.\d+)?)_h(\d+(?:\.\d+)?)$"
)


def get_shifted_windows():
    """Apply THETA_OFFSET_DEG consistently to all 4 peak windows."""
    windows = []
    for key, label, c_raw, hw, col in PEAK_WINDOWS_RAW:
        if abs(THETA_OFFSET_DEG) < 1e-9:
            c = c_raw
        else:
            c = (c_raw + THETA_OFFSET_DEG) % 180.0
            # Keep window centered smoothly if it straddles 180 -> 0
            if c > 180.0 - hw:
                c -= 180.0
        windows.append((key, label, c, hw, col))
    return windows


PEAK_WINDOWS = get_shifted_windows()


def resolve_base_dir():
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        if p.exists():
            return p
        raise FileNotFoundError(f"CLI path does not exist: {p}")

    candidates = [
        Path(f"/home/amsalda/Co3rd_Ta_S2/zfAMR_results_{TAG}"),  # canonical main.py output
        Path("/home/amsalda/Co3rd_Ta_S2/zfAMR_FC_results/theta_correct_no_sat_under90"),
        Path("/Co3rd_Ta_S2/zfAMR_FC_results/theta_correct_no_sat_under90"),
        Path("."),
    ]
    for cand in candidates:
        if cand.exists():
            for item in cand.iterdir():
                if item.is_dir() and FOLDER_PATTERN.match(item.name):
                    return cand
    raise FileNotFoundError(
        "No matching simulation folders found. Pass the parent directory as an argument."
    )


# =============================================================================
# MATH, INTERPOLATION & FIXED-WINDOW PEAK EXTRACTION
# =============================================================================
def compute_amr_xx(rxx):
    rxx = np.asarray(rxx, dtype=float)
    avg = float(np.mean(rxx))
    return ((rxx - avg) / avg) * 100.0, avg


def compute_amr_xy(rxy, rxx_avg_fallback=1.0):
    rxy = np.asarray(rxy, dtype=float)
    avg = float(np.mean(rxy))
    denom = abs(avg) if abs(avg) > 1e-12 else abs(rxx_avg_fallback)
    return ((rxy - avg) / denom) * 100.0, avg


def rotate_and_invert_tensor(sxx0, syy0, sxy_sym0, sxy_anti0, phi_deg):
    phi = np.deg2rad(phi_deg)
    c2 = np.cos(2.0 * phi)
    s2 = np.sin(2.0 * phi)

    s0 = 0.5 * (sxx0 + syy0)
    s1 = 0.5 * (sxx0 - syy0)
    s2_cryst = sxy_sym0

    s_par = s0 + s1 * c2 + s2_cryst * s2
    s_perp = s0 - s1 * c2 - s2_cryst * s2
    s_xy_sym = -s1 * s2 + s2_cryst * c2
    s_xy_anti = sxy_anti0

    s_12 = s_xy_sym + s_xy_anti
    s_21 = s_xy_sym - s_xy_anti

    det = s_par * s_perp - s_12 * s_21
    rho_xx = s_perp / det
    rho_yy = s_par / det
    rho_xy = -s_12 / det
    return rho_xx, rho_yy, rho_xy


def build_periodic_evaluator(thetas_deg, y_vals):
    """Return a callable f(theta_deg_array) periodic over 360 degrees."""
    order = np.argsort(thetas_deg)
    th = np.asarray(thetas_deg, dtype=float)[order]
    y = np.asarray(y_vals, dtype=float)[order]

    mask = np.concatenate([[True], np.diff(th) > 1e-4])
    th = th[mask]
    y = y[mask]
    if len(th) > 1 and abs((th[-1] - th[0]) - 360.0) < 1e-3:
        th = th[:-1]
        y = y[:-1]

    th_ext = np.concatenate([th, [th[0] + 360.0]])
    y_ext = np.concatenate([y, [y[0]]])

    if HAS_SCIPY and len(th) >= 4:
        cs = CubicSpline(th_ext, y_ext, bc_type="periodic")
        def eval_fn(th_query):
            q = ((np.asarray(th_query, dtype=float) - th[0]) % 360.0) + th[0]
            return cs(q)
        return eval_fn
    else:
        def eval_fn(th_query):
            q = ((np.asarray(th_query, dtype=float) - th[0]) % 360.0) + th[0]
            return np.interp(q, th_ext, y_ext)
        return eval_fn


def extract_4_window_peaks(thetas_deg, y_vals, step_deg=0.25):
    """
    Inside each of the 4 fixed windows [center - hw, center + hw], find the
    highest strict interior local maximum (with 3-point parabolic refinement).
    Returns dict: key -> {"theta": float or np.nan, "amp": float or np.nan, "found": bool}.
    If no interior local max exists (e.g. monotonic slope at small chi), returns NaN.
    """
    eval_fn = build_periodic_evaluator(thetas_deg, y_vals)
    out = {}

    for key, _, center, hw, _ in PEAK_WINDOWS:
        lo = center - hw
        hi = center + hw
        n_pts = max(21, int(round((hi - lo) / step_deg)) + 1)
        th_grid = np.linspace(lo, hi, n_pts)
        y_grid = eval_fn(th_grid)
        dth = th_grid[1] - th_grid[0]

        # Strict interior local maxima (never picks a rising/falling boundary edge)
        interior_idx = []
        for i in range(1, n_pts - 1):
            if y_grid[i] > y_grid[i - 1] and y_grid[i] >= y_grid[i + 1]:
                interior_idx.append(i)

        if not interior_idx:
            out[key] = {"theta": np.nan, "amp": np.nan, "found": False}
            continue

        # Pick the highest interior local max inside this window
        best_i = max(interior_idx, key=lambda idx: y_grid[idx])
        ym, y0, yp = y_grid[best_i - 1], y_grid[best_i], y_grid[best_i + 1]
        denom = ym - 2.0 * y0 + yp
        delta = 0.5 * (ym - yp) / denom if abs(denom) > 1e-14 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))

        th_pk = float(th_grid[best_i] + delta * dth)
        amp_pk = float(y0 - 0.25 * (ym - yp) * delta)
        out[key] = {"theta": th_pk, "amp": amp_pk, "found": True}

    return out


def compute_fourier_harmonics(thetas_deg, y_vals, max_k=MAX_HARMONIC):
    th_rad = np.deg2rad(thetas_deg)
    cols = [np.ones_like(th_rad)]
    for k in range(1, max_k + 1):
        cols.append(np.cos(k * th_rad))
        cols.append(np.sin(k * th_rad))
    coeffs, _, _, _ = np.linalg.lstsq(np.column_stack(cols), y_vals, rcond=None)

    harmonics = {0: (float(coeffs[0]), 0.0)}
    for k in range(1, max_k + 1):
        ak, bk = float(coeffs[2 * k - 1]), float(coeffs[2 * k])
        harmonics[k] = (float(np.hypot(ak, bk)), float(np.rad2deg(np.arctan2(bk, ak))))

    c2 = harmonics[2][0]
    higher_even_sq = sum(harmonics[k][0] ** 2 for k in range(4, max_k + 1, 2))
    odd_sq = sum(harmonics[k][0] ** 2 for k in range(1, max_k + 1, 2))
    r_non2 = float(np.sqrt(higher_even_sq) / c2) if c2 > 1e-12 else np.nan
    r_odd = float(np.sqrt(odd_sq) / max(c2, 1e-12))
    return harmonics, r_non2, r_odd


def check_180_periodicity(thetas_deg, y_vals):
    ev = build_periodic_evaluator(thetas_deg, y_vals)
    th_test = np.linspace(0.0, 180.0, 360, endpoint=False)
    return float(np.max(np.abs(ev(th_test) - ev(th_test + 180.0))))


# =============================================================================
# DATA LOADER
# =============================================================================
def load_folder_data(output_dir):
    json_files = sorted(list(output_dir.glob("results_*.json")))
    if not json_files:
        return None

    chi_phi_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    meta_info = {"L": L_DEFAULT, "J_mult": J_MULT_DEFAULT}

    opt_keys = [
        "rho_xx", "rho_yy", "rho_xy", "sigma_xx", "sigma_yy",
        "sigma_xy", "sigma_xy_sym", "sigma_xy_anti",
        "dos_EF", "dos_Ta_EF", "dos_Co_EF", "mean_Sz", "scalar_chirality",
        "mean_cant_angle_deg", "max_cant_angle_deg"
    ]

    for json_path in json_files:
        with open(json_path, "r") as f:
            data = json.load(f)

        meta = data.get("metadata", {})
        if "L" in meta:
            meta_info["L"] = meta["L"]
        if "J_mult" in meta:
            meta_info["J_mult"] = meta["J_mult"]

        if "chi" in meta:
            chi_val = float(meta["chi"])
        else:
            m_chi = re.search(r"chi(\d+(?:\.\d+)?)", json_path.name)
            chi_val = float(m_chi.group(1)) if m_chi else 1.0

        if "phi_deg" in meta:
            phi_val = float(meta["phi_deg"])
        else:
            m_phi = re.search(r"phi(\d+(?:\.\d+)?)", json_path.name)
            phi_val = float(m_phi.group(1)) if m_phi else 0.0

        for res in data.get("results", []):
            th_deg = round((float(res["theta_deg"]) + THETA_OFFSET_DEG) % 360.0, 4)
            bucket = chi_phi_data[chi_val][phi_val][th_deg]

            for key in opt_keys:
                if key in res:
                    val = res[key][0] if isinstance(res[key], list) else res[key]
                    bucket[key].append(float(val))

            if "rho_xy" not in res and "sigma_xx" in res and "sigma_xy" in res:
                sxx_t = float(res["sigma_xx"][0] if isinstance(res["sigma_xx"], list) else res["sigma_xx"])
                sxy_t = float(res["sigma_xy"][0] if isinstance(res["sigma_xy"], list) else res["sigma_xy"])
                bucket["rho_xy"].append(-sxy_t / (sxx_t ** 2 + sxy_t ** 2))

    stitched = defaultdict(dict)
    for chi_val, phi_dict in chi_phi_data.items():
        for phi_val, th_dict in phi_dict.items():
            thetas = np.array(sorted(th_dict.keys()), dtype=float)
            entry = {"theta_deg": thetas}
            for key in opt_keys:
                vals = [np.mean(th_dict[th][key]) for th in thetas if key in th_dict[th]]
                if len(vals) == len(thetas):
                    entry[key] = np.array(vals, dtype=float)
            if "rho_xx" in entry:
                entry["amr_xx"], entry["rho_xx_avg"] = compute_amr_xx(entry["rho_xx"])
            if "rho_xy" in entry:
                entry["amr_xy"], entry["rho_xy_avg"] = compute_amr_xy(
                    entry["rho_xy"], entry.get("rho_xx_avg", 1.0)
                )
            stitched[chi_val][phi_val] = entry

    return stitched, meta_info


# =============================================================================
# PER-(FOLDER, CHI) PLOTS
# =============================================================================
def make_verification_figure(save_path, cfg_type, eta_0, h_0, chi_val, stitched_phi, discrete_4pks):
    chi_lbl = f"{int(chi_val)}" if float(chi_val).is_integer() else f"{chi_val}"
    fig, ax = plt.subplots(figsize=(12, 5.5))

    # Shade the 4 windows on both [0, 180) and [180, 360)
    for key, label, c, hw, col in PEAK_WINDOWS:
        lo, hi = c - hw, c + hw
        for shift in [0.0, 180.0, 360.0]:
            a, b = lo + shift, hi + shift
            if b > 0.0 and a < 360.0:
                ax.axvspan(max(0.0, a), min(360.0, b), color=col, alpha=0.35, zorder=0)
        # Label the first occurrence cleanly near top
        c_disp = c % 180.0
        ax.text(c_disp, 0.96, key, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=10, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor=col, edgecolor="gray", alpha=0.85))

    plot_specs = [
        (0.0,  "forestgreen", "-",  "o", r"$\phi = 0^\circ$"),
        (45.0, "purple",      "--", "^", r"$\phi = 45^\circ$"),
        (90.0, "firebrick",   "-",  "s", r"$\phi = 90^\circ$"),
    ]
    for p_deg, col, ls, mk, lbl in plot_specs:
        if p_deg not in stitched_phi:
            continue
        d = stitched_phi[p_deg]
        ax.plot(d["theta_deg"], d["amr_xx"], color=col, linestyle=ls, marker=mk,
                markersize=3.5, linewidth=1.8, label=lbl, zorder=3)

        pks = discrete_4pks[p_deg]
        for key, _, _, _, _ in PEAK_WINDOWS:
            if pks[key]["found"]:
                th_p = pks[key]["theta"] % 180.0
                amp_p = pks[key]["amp"]
                # Mark both copies in [0, 180) and [180, 360)
                ax.scatter([th_p, th_p + 180.0], [amp_p, amp_p], s=100, marker="*",
                           facecolor="yellow", edgecolor=col, linewidth=1.3, zorder=5)

    ax.axhline(0, color="black", linestyle="--", linewidth=0.9)
    ax.set_xlim(0, 360)
    ax.set_xticks(np.arange(0, 361, 45))
    ax.set_xlabel(r"Field Angle $\theta$ (deg)", fontsize=11)
    ax.set_ylabel(r"AMR$_{xx}$ (%)", fontsize=11)
    ax.set_title(
        f"4-Window Peak Verification [{cfg_type}, $\\chi={chi_lbl}$, $h_0={h_0}$ T, $\\eta_0={eta_0}$ eV]\n"
        f"Yellow stars = detected interior local maxima inside fixed M, R1, R2, R3 windows",
        fontsize=12, fontweight="bold"
    )
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def make_4peaks_vs_phi_figure(
    save_path, cfg_type, eta_0, h_0, chi_val, meta_info,
    cont_4pks_by_phi, discrete_4pks_by_phi
):
    """
    2x2 grid: one dedicated panel for each of the 4 peaks (M, R1, R2, R3),
    showing theta_peak(phi) (left axis) and AMR_xx amplitude(phi) (right axis).
    """
    chi_lbl = f"{int(chi_val)}" if float(chi_val).is_integer() else f"{chi_val}"
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    axes_flat = axes.flatten()

    for ax, (key, label, c, hw, _) in zip(axes_flat, PEAK_WINDOWS):
        th_cont = np.array([cont_4pks_by_phi[i][key]["theta"] for i in range(len(PHI_CONT_GRID))])
        amp_cont = np.array([cont_4pks_by_phi[i][key]["amp"] for i in range(len(PHI_CONT_GRID))])

        disc_phis = sorted(discrete_4pks_by_phi.keys())
        th_disc = np.array([discrete_4pks_by_phi[p][key]["theta"] for p in disc_phis])
        amp_disc = np.array([discrete_4pks_by_phi[p][key]["amp"] for p in disc_phis])

        # Left axis: Peak position theta_peak(phi)
        ax.plot(PHI_CONT_GRID, th_cont, color="navy", linewidth=2.4, label=r"$\theta_{\mathrm{peak}}(\phi)$ (exact rotation)")
        ax.scatter(disc_phis, th_disc, s=65, marker="o", facecolor="gold", edgecolor="navy",
                   linewidth=1.3, zorder=5, label="Discrete JSON peaks")

        # Reference slopes anchored at first valid point
        valid_idx = np.where(~np.isnan(th_cont))[0]
        if len(valid_idx) > 0:
            i0 = valid_idx[0]
            th_ref = th_cont[i0]
            phi_ref = PHI_CONT_GRID[i0]
            ax.axhline(th_ref, color="gray", linestyle=":", linewidth=1.4,
                       label=r"Crystal-pinned ($d\theta/d\phi = 0$)")
            ax.plot(PHI_CONT_GRID, th_ref + (PHI_CONT_GRID - phi_ref),
                    color="dimgray", linestyle="-.", linewidth=1.2,
                    label=r"Current-tracking ($d\theta/d\phi = 1$)")

            # Compute total drift across available phi range
            th_span = np.nanmax(th_cont) - np.nanmin(th_cont)
            ax.text(0.03, 0.94, f"Total shift $\\Delta\\theta = {th_span:.1f}^\\circ$",
                    transform=ax.transAxes, va="top", ha="left", fontsize=9.5,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="navy", alpha=0.85))
        else:
            ax.text(0.5, 0.5, "No interior local max\n(ripple absent at this $\\chi$)",
                    transform=ax.transAxes, ha="center", va="center", fontsize=11, color="gray")

        ax.set_ylim(c - hw, c + hw)
        ax.set_ylabel(r"Peak Position $\theta_{\mathrm{peak}}$ (deg)", fontsize=10.5, color="navy")
        ax.tick_params(axis="y", labelcolor="navy")
        ax.set_title(f"{label}  [window: {c - hw:.1f}° to {c + hw:.1f}°]", fontsize=11.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.7)

        # Right axis: Peak height AMR_xx(theta_peak) vs phi
        ax_r = ax.twinx()
        ax_r.plot(PHI_CONT_GRID, amp_cont, color="crimson", linestyle="--", linewidth=1.8,
                  alpha=0.85, label=r"Peak AMR$_{xx}$ (%) (right)")
        ax_r.scatter(disc_phis, amp_disc, s=35, marker="s", color="crimson", alpha=0.85, zorder=4)
        ax_r.set_ylabel(r"Peak AMR$_{xx}$ (%)", fontsize=10.5, color="crimson")
        ax_r.tick_params(axis="y", labelcolor="crimson")

        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax_r.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8.0, framealpha=0.9)

    axes[1, 0].set_xlabel(r"Current Angle $\phi$ (deg)", fontsize=11)
    axes[1, 1].set_xlabel(r"Current Angle $\phi$ (deg)", fontsize=11)
    axes[1, 0].set_xticks(TARGET_PHIS_DISCRETE)
    axes[1, 1].set_xticks(TARGET_PHIS_DISCRETE)

    fig.suptitle(
        f"Peak-by-Peak Evolution vs. Current Angle $\\phi$ [{cfg_type}, $\\chi={chi_lbl}$, $h_0={h_0}$ T]\n"
        f"$L={meta_info['L']}$, $\\eta_0={eta_0}$ eV, $J_{{CoTa}}={meta_info['J_mult']} J_{{Co}}$",
        fontsize=13.5, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=300)
    plt.close()


def make_tensor_decomposition_figure(
    save_path, cfg_type, eta_0, h_0, chi_val, meta_info,
    thetas_deg, sxx0, syy0, sxy_sym0, sxy_anti0, stitched_phi
):
    chi_lbl = f"{int(chi_val)}" if float(chi_val).is_integer() else f"{chi_val}"
    s0 = 0.5 * (sxx0 + syy0)
    s1 = 0.5 * (sxx0 - syy0)
    s2 = sxy_sym0
    s_anti = sxy_anti0

    amr_iso, _ = compute_amr_xx(1.0 / s0)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 11), sharex=True)

    ax1.plot(thetas_deg, s0, "k-", linewidth=2.2, label=r"$\sigma_0 = \frac{1}{2}(\sigma_{xx}+\sigma_{yy})$ (Isotropic Scalar)")
    ax1_r = ax1.twinx()
    ax1_r.plot(thetas_deg, s1, "b--", linewidth=1.8, label=r"$\sigma_1 = \frac{1}{2}(\sigma_{xx}-\sigma_{yy})$")
    ax1_r.plot(thetas_deg, s2, "r-.", linewidth=1.8, label=r"$\sigma_2 = \sigma_{xy}^{\mathrm{sym}}$")
    ax1_r.plot(thetas_deg, s_anti, "m:", linewidth=2.0, label=r"$\sigma_{xy}^{\mathrm{anti}}$ (Topological/AHE)")
    ax1.set_ylabel(r"Isotropic $\sigma_0$ ($e^2/h$)", fontsize=11)
    ax1_r.set_ylabel(r"$\sigma_1, \sigma_2, \sigma_{xy}^{\mathrm{anti}}$ ($e^2/h$)", fontsize=11)
    ax1.set_title(
        f"Crystal-Frame Conductivity Tensor Invariants [{cfg_type}, $\\chi={chi_lbl}$, $h_0={h_0}$ T]\n"
        f"$L={meta_info['L']}$, $\\eta_0={eta_0}$ eV, $J_{{CoTa}}={meta_info['J_mult']} J_{{Co}}$",
        fontsize=13, fontweight="bold"
    )
    ax1.grid(True, linestyle=":", alpha=0.7)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=9, ncol=2)

    ax2.plot(thetas_deg, (s1 / s0) * 100.0, "b-", linewidth=1.8, label=r"$\sigma_1 / \sigma_0$ (%)")
    ax2.plot(thetas_deg, (s2 / s0) * 100.0, "r-", linewidth=1.8, label=r"$\sigma_2 / \sigma_0$ (%)")
    ax2.plot(thetas_deg, (s_anti / s0) * 100.0, "m--", linewidth=1.8, label=r"$\sigma_{xy}^{\mathrm{anti}} / \sigma_0$ (%)")
    ax2.plot(thetas_deg, (np.hypot(s1, s2) / s0) * 100.0, "k:", linewidth=2.0,
             label=r"Total Nematic $\sqrt{\sigma_1^2+\sigma_2^2}/\sigma_0$ (%)")
    ax2.axhline(0, color="gray", linewidth=0.9, linestyle="--")
    ax2.set_ylabel("Relative to $\\sigma_0$ (%)", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.7)
    ax2.legend(loc="upper right", fontsize=9.5, ncol=2)

    ax3.plot(thetas_deg, amr_iso, "k-", linewidth=2.5, label=r"Pure Isotropic Scalar $\mathrm{AMR}_0$ from $1/\sigma_0(\theta)$")
    for p_deg, col, ls in [(0.0, "forestgreen", "--"), (45.0, "purple", "-."), (90.0, "firebrick", "--")]:
        if p_deg in stitched_phi:
            ax3.plot(stitched_phi[p_deg]["theta_deg"], stitched_phi[p_deg]["amr_xx"],
                     color=col, linestyle=ls, linewidth=1.8, label=f"Full AMR$_{{xx}}$ ($\\phi={int(p_deg)}^\\circ$)")
    ax3.axhline(0, color="gray", linewidth=0.9, linestyle="--")
    ax3.set_xlabel(r"Field Angle $\theta$ (deg)", fontsize=11)
    ax3.set_ylabel(r"AMR$_{xx}$ (%)", fontsize=11)
    ax3.set_xticks(np.arange(0, 361, 45))
    ax3.grid(True, linestyle=":", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=9.5, ncol=2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def make_fourier_harmonics_figure(save_path, cfg_type, eta_0, h_0, chi_val, harmonics_xx_by_phi, harmonics_xy_by_phi):
    chi_lbl = f"{int(chi_val)}" if float(chi_val).is_integer() else f"{chi_val}"
    ks = list(range(1, MAX_HARMONIC + 1))
    phis = sorted(harmonics_xx_by_phi.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, h_dict, title_str in [
        (ax1, harmonics_xx_by_phi, r"Longitudinal $\mathrm{AMR}_{xx}(\theta)$ Harmonics"),
        (ax2, harmonics_xy_by_phi, r"Transverse $\mathrm{AMR}_{xy}(\theta)$ Harmonics"),
    ]:
        for p in phis:
            h_map, r_non2, _ = h_dict[p]
            amps = [h_map[k][0] for k in ks]
            frac = float(np.clip(p / 90.0, 0.0, 1.0))
            col = (frac, 0.0, 1.0 - frac)
            ax.plot(ks, amps, marker="o", markersize=5.5, linewidth=1.8, color=col,
                    label=f"$\\phi={int(p)}^\\circ$ ($R_{{\\mathrm{{non2f}}}}={r_non2:.2f}$)")
        ax.set_xticks(ks)
        ax.set_xlabel("Harmonic Order $k$", fontsize=11)
        ax.set_ylabel("Fourier Amplitude $|c_k|$ (% AMR)", fontsize=11)
        ax.set_title(title_str, fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        f"Fourier Harmonic Spectrum [{cfg_type}, $\\chi={chi_lbl}$, $h_0={h_0}$ T] | "
        f"$R_{{\\mathrm{{non2f}}}} = \\sqrt{{\\sum_{{n\\geq 2}} |c_{{2n}}|^2}} / |c_2|$",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(save_path, dpi=300)
    plt.close()


# =============================================================================
# CROSS-RUN (VS. CHI OR CHI*H0) 4-PEAK SUMMARY PLOTS
# =============================================================================
def make_cross_4peaks_vs_chi_figures(summary_dir, cross_records):
    grouped = defaultdict(list)
    for rec in cross_records:
        grouped[(rec["cfg_type"], rec["eta_0"])].append(rec)

    phi_styles = [
        (0.0,  "forestgreen", "o", "-",  r"$\phi = 0^\circ$"),
        (45.0, "purple",      "^", "--", r"$\phi = 45^\circ$"),
        (90.0, "firebrick",   "s", "-",  r"$\phi = 90^\circ$"),
    ]

    for (cfg_type, eta_0), recs in grouped.items():
        unique_h = sorted(set(r["h_0"] for r in recs))
        unique_alphas = sorted(set((r["alpha"], r["chi"], r["h_0"]) for r in recs))
        if len(unique_alphas) < 2:
            continue

        # If single fixed h_0 (e.g. Phase 2A chi_sweep), plot directly vs chi; else vs alpha = chi * h_0
        use_chi_axis = (len(unique_h) == 1)
        x_key = "chi" if use_chi_axis else "alpha"
        x_label = (f"Spin Canting Susceptibility $\\chi$ (at fixed $h_0 = {unique_h[0]}$ T)"
                   if use_chi_axis else r"Effective Canting Strength $\alpha = \chi \cdot h_0$ (T)")

        # --- FIGURE A: 4-Panel Peak Position theta_peak vs. chi ---
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
        for ax, (key, label, c, hw, _) in zip(axes.flatten(), PEAK_WINDOWS):
            for p_deg, col, mk, ls, p_lbl in phi_styles:
                sub = [r for r in recs if abs(r["phi_deg"] - p_deg) < 1e-3]
                sub.sort(key=lambda r: r[x_key])
                if not sub:
                    continue
                xs = np.array([r[x_key] for r in sub], dtype=float)
                ths = np.array([r["peaks4"][key]["theta"] for r in sub], dtype=float)
                ax.plot(xs, ths, color=col, marker=mk, linestyle=ls, linewidth=2.0,
                        markersize=6, label=p_lbl)

            ax.set_ylim(c - hw, c + hw)
            ax.set_ylabel(r"$\theta_{\mathrm{peak}}$ (deg)", fontsize=11)
            ax.set_title(f"{label} Position vs. $\\chi$", fontsize=12, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.7)
            ax.legend(loc="best", fontsize=9.5)

        axes[1, 0].set_xlabel(x_label, fontsize=11)
        axes[1, 1].set_xlabel(x_label, fontsize=11)
        fig.suptitle(
            f"Point 3: 4-Peak Angular Positions vs. Canting [{cfg_type}, $\\eta_0={eta_0}$ eV]\n"
            f"(Flat = symmetry/eigenstate-pinned; drifting or sudden onset = band edge crossing $E_F$)",
            fontsize=13.5, fontweight="bold"
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out_pos = summary_dir / f"CrossSummary_4Peaks_Position_vs_Chi_{cfg_type}_eta{eta_0}.pdf"
        plt.savefig(out_pos, dpi=300)
        plt.close()
        print(f"  -> Saved {out_pos.name}", flush=True)

        # --- FIGURE B: 4-Panel Peak Amplitude AMR_xx(theta_peak) vs. chi ---
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
        for ax, (key, label, _, _, _) in zip(axes.flatten(), PEAK_WINDOWS):
            for p_deg, col, mk, ls, p_lbl in phi_styles:
                sub = [r for r in recs if abs(r["phi_deg"] - p_deg) < 1e-3]
                sub.sort(key=lambda r: r[x_key])
                if not sub:
                    continue
                xs = np.array([r[x_key] for r in sub], dtype=float)
                amps = np.array([r["peaks4"][key]["amp"] for r in sub], dtype=float)
                ax.plot(xs, amps, color=col, marker=mk, linestyle=ls, linewidth=2.0,
                        markersize=6, label=p_lbl)

            ax.axhline(0, color="gray", linestyle="--", linewidth=0.9)
            ax.set_ylabel(r"Peak AMR$_{xx}$ (%)", fontsize=11)
            ax.set_title(f"{label} Amplitude vs. $\\chi$", fontsize=12, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.7)
            ax.legend(loc="best", fontsize=9.5)

        axes[1, 0].set_xlabel(x_label, fontsize=11)
        axes[1, 1].set_xlabel(x_label, fontsize=11)
        fig.suptitle(
            f"Point 3: 4-Peak Amplitudes vs. Canting [{cfg_type}, $\\eta_0={eta_0}$ eV]\n"
            f"(Missing points at small $\\chi$ indicate ripple has not yet formed)",
            fontsize=13.5, fontweight="bold"
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out_amp = summary_dir / f"CrossSummary_4Peaks_Amplitude_vs_Chi_{cfg_type}_eta{eta_0}.pdf"
        plt.savefig(out_amp, dpi=300)
        plt.close()
        print(f"  -> Saved {out_amp.name}", flush=True)

        # --- FIGURE C: Fourier Harmonic Onset vs. chi (phi = 0 & phi = 90) ---
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), sharex=True)
        for ax, target_phi in [(ax1, 0.0), (ax2, 90.0)]:
            sub = [r for r in recs if abs(r["phi_deg"] - target_phi) < 1e-3]
            sub.sort(key=lambda r: r[x_key])
            if not sub:
                continue
            xs = [r[x_key] for r in sub]
            for k, col, m in [(2, "navy", "o"), (4, "firebrick", "s"), (6, "forestgreen", "^"), (8, "darkorange", "d")]:
                ax.plot(xs, [r["harmonics_xx"][k][0] for r in sub], color=col, marker=m,
                        linewidth=2.0, label=f"$|c_{{{k}}}|$ ({k}-fold)")
            ax_r = ax.twinx()
            ax_r.plot(xs, [r["r_non2_xx"] for r in sub], "k--x", linewidth=1.8, label=r"$R_{\mathrm{non2f}}$ (right)")
            ax_r.set_ylabel(r"Non-2-Fold Ratio $R_{\mathrm{non2f}}$", fontsize=11)
            ax.set_xlabel(x_label, fontsize=11)
            ax.set_ylabel(r"$\mathrm{AMR}_{xx}$ Harmonic $|c_k|$ (%)", fontsize=11)
            ax.set_title(f"$\\mathrm{{AMR}}_{{xx}}$ Harmonics ($\\phi={int(target_phi)}^\\circ$)",
                         fontsize=12, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.7)
            l1, lb1 = ax.get_legend_handles_labels()
            l2, lb2 = ax_r.get_legend_handles_labels()
            ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.8)

        fig.suptitle(
            f"Point 2 & 3: Onset of Non-2-Fold Harmonics vs. Canting [{cfg_type}, $\\eta_0={eta_0}$ eV]",
            fontsize=13, fontweight="bold"
        )
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        out_h = summary_dir / f"CrossSummary_Harmonics_vs_Chi_{cfg_type}_eta{eta_0}.pdf"
        plt.savefig(out_h, dpi=300)
        plt.close()
        print(f"  -> Saved {out_h.name}", flush=True)


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    base_dir = resolve_base_dir()
    print(f"Base directory: {base_dir.resolve()}", flush=True)
    print(f"THETA_OFFSET_DEG = {THETA_OFFSET_DEG} deg", flush=True)
    print("Active 4 Peak Windows:", [(k, f"[{c - hw:.1f}, {c + hw:.1f}]") for k, _, c, hw, _ in PEAK_WINDOWS], flush=True)

    matched_dirs = []
    for item in sorted(base_dir.iterdir()):
        if item.is_dir():
            m = FOLDER_PATTERN.match(item.name)
            if m:
                matched_dirs.append((item, m.group(1), float(m.group(2)), float(m.group(3))))

    if not matched_dirs:
        raise FileNotFoundError(f"No matching simulation folders found in {base_dir}")

    print(f"Found {len(matched_dirs)} matching simulation folders.", flush=True)
    summary_dir = base_dir / "phase1_cross_summary"
    summary_dir.mkdir(exist_ok=True)

    csv_rows = []
    cross_records = []

    for output_dir, cfg_type, eta_0, h_0 in matched_dirs:
        print(f"\n{'=' * 78}\nProcessing: {output_dir.name}\n{'=' * 78}", flush=True)
        loaded = load_folder_data(output_dir)
        if loaded is None:
            print("  [Skipping] No results_*.json files found.", flush=True)
            continue

        stitched_all, meta_info = loaded
        phase1_dir = output_dir / "phase1_analysis"
        phase1_dir.mkdir(exist_ok=True)

        for chi_val in sorted(stitched_all.keys()):
            chi_lbl = f"{int(chi_val)}" if float(chi_val).is_integer() else f"{chi_val}"
            stitched_phi = stitched_all[chi_val]

            avail_phis = [p for p in TARGET_PHIS_DISCRETE if p in stitched_phi]
            if not avail_phis:
                continue

            print(f"  [chi={chi_lbl}, h0={h_0} T, alpha={chi_val * h_0:.1f}] Phis: {avail_phis}", flush=True)

            discrete_4pks = {}
            harmonics_xx_by_phi = {}
            harmonics_xy_by_phi = {}

            for p in avail_phis:
                d = stitched_phi[p]
                th = d["theta_deg"]
                amr_xx = d["amr_xx"]
                amr_xy = d["amr_xy"]

                err_180 = check_180_periodicity(th, amr_xx)
                pks4 = extract_4_window_peaks(th, amr_xx)
                discrete_4pks[p] = pks4

                h_xx, r_non2_xx, _ = compute_fourier_harmonics(th, amr_xx)
                h_xy, r_non2_xy, _ = compute_fourier_harmonics(th, amr_xy)
                harmonics_xx_by_phi[p] = (h_xx, r_non2_xx, 0.0)
                harmonics_xy_by_phi[p] = (h_xy, r_non2_xy, 0.0)

                pk_str = " | ".join(
                    f"{k}:{pks4[k]['theta']:5.1f}d({pks4[k]['amp']:+5.1f}%)" if pks4[k]["found"] else f"{k}:  --  "
                    for k, _, _, _, _ in PEAK_WINDOWS
                )
                print(f"    phi={p:4.1f} | {pk_str} | R_non2f={r_non2_xx:.2f} | 180err={err_180:.1e}", flush=True)

                row = {
                    "folder": output_dir.name, "cfg_type": cfg_type,
                    "eta_0": eta_0, "h_0": h_0, "chi": chi_val, "alpha_chi_h0": chi_val * h_0,
                    "phi_deg": p, "R_non2f_xx": round(r_non2_xx, 5), "err_180_xx": f"{err_180:.2e}",
                }
                for k, _, _, _, _ in PEAK_WINDOWS:
                    row[f"{k}_theta_deg"] = "" if np.isnan(pks4[k]["theta"]) else round(pks4[k]["theta"], 3)
                    row[f"{k}_amp_pct"] = "" if np.isnan(pks4[k]["amp"]) else round(pks4[k]["amp"], 3)
                csv_rows.append(row)

                cross_records.append({
                    "cfg_type": cfg_type, "eta_0": eta_0, "h_0": h_0,
                    "chi": chi_val, "alpha": chi_val * h_0, "phi_deg": p,
                    "peaks4": pks4, "harmonics_xx": h_xx, "r_non2_xx": r_non2_xx,
                })

            # Plot 1: 4-Window Verification Figure
            v_path = phase1_dir / f"Verify_4Windows_chi{chi_lbl}.pdf"
            make_verification_figure(v_path, cfg_type, eta_0, h_0, chi_val, stitched_phi, discrete_4pks)
            print(f"    -> Saved {v_path.name}", flush=True)

            # Plot 2 & 3: Continuous Phi 4-Peak Tracking & Tensor Decomposition
            has_tensor = (
                0.0 in stitched_phi
                and all(k in stitched_phi[0.0] for k in ["sigma_xx", "sigma_yy", "sigma_xy_sym", "sigma_xy_anti"])
            )
            if has_tensor:
                d0 = stitched_phi[0.0]
                th0 = d0["theta_deg"]
                sxx0, syy0 = d0["sigma_xx"], d0["sigma_yy"]
                sxy_s0, sxy_a0 = d0["sigma_xy_sym"], d0["sigma_xy_anti"]

                # Exact rotation check vs discrete JSONs
                max_err = 0.0
                for p in avail_phis:
                    rxx_an, _, _ = rotate_and_invert_tensor(sxx0, syy0, sxy_s0, sxy_a0, p)
                    if len(stitched_phi[p]["theta_deg"]) == len(th0):
                        max_err = max(max_err, float(np.max(np.abs(rxx_an - stitched_phi[p]["rho_xx"]))))
                print(f"    [Tensor Rotation Check] max |rho_xx_analytic - rho_xx_JSON| = {max_err:.2e}", flush=True)

                cont_4pks_by_phi = []
                for p_c in PHI_CONT_GRID:
                    rxx_c, _, _ = rotate_and_invert_tensor(sxx0, syy0, sxy_s0, sxy_a0, p_c)
                    axx_c, _ = compute_amr_xx(rxx_c)
                    cont_4pks_by_phi.append(extract_4_window_peaks(th0, axx_c))

                p_phi = phase1_dir / f"Peaks_vs_Phi_4Panels_chi{chi_lbl}.pdf"
                make_4peaks_vs_phi_figure(
                    p_phi, cfg_type, eta_0, h_0, chi_val, meta_info,
                    cont_4pks_by_phi, discrete_4pks
                )
                print(f"    -> Saved {p_phi.name}", flush=True)

                p_ten = phase1_dir / f"TensorDecomposition_chi{chi_lbl}.pdf"
                make_tensor_decomposition_figure(
                    p_ten, cfg_type, eta_0, h_0, chi_val, meta_info,
                    th0, sxx0, syy0, sxy_s0, sxy_a0, stitched_phi
                )
                print(f"    -> Saved {p_ten.name}", flush=True)

            # Plot 4: Fourier Harmonics
            p_four = phase1_dir / f"FourierHarmonics_chi{chi_lbl}.pdf"
            make_fourier_harmonics_figure(
                p_four, cfg_type, eta_0, h_0, chi_val, harmonics_xx_by_phi, harmonics_xy_by_phi
            )
            print(f"    -> Saved {p_four.name}", flush=True)

    # Save master CSV table & cross-chi 4-peak summary plots
    if csv_rows:
        csv_path = summary_dir / "peaks_4windows_table.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nSaved 4-peak CSV table to: {csv_path}", flush=True)

    make_cross_4peaks_vs_chi_figures(summary_dir, cross_records)
    print("\nWindowed 4-peak analysis complete!", flush=True)


if __name__ == "__main__":
    main()
