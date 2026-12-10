# -*- coding: utf-8 -*-
"""
Dedicated Phase 2A Plotter (Point 3: 4-Peak Evolution & Microscopic Diagnostics vs. chi)
Strictly reads ONLY /home/amsalda/Co3rd_Ta_S2/zfAMR_FC_results/chi_sweep_results_<TAG>/ (canonical runs; TAG in canonical_params.py)
and saves plots to /home/amsalda/Co3rd_Ta_S2/zfAMR_FC_results/chi_sweep_results_<TAG>/phase2A_plots/.
"""
import os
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


CHI_ROOT = Path(f"/home/amsalda/Co3rd_Ta_S2/zfAMR_FC_results/chi_sweep_results_{TAG}")  # canonical
if not CHI_ROOT.exists() and TAG == "tperp0.065_V0.07":
    # existing chi sweep with the canonical parameters (t_perp 0.065, V_CoTa 0.07)
    CHI_ROOT = Path("/home/amsalda/Co3rd_Ta_S2/zfAMR_FC_results/chi_sweep_results")
THETA_OFFSET_DEG = 0.0  # Matches raw simulation figure (green main peak ~126, red ~140)
MAX_HARMONIC = 12

# Exact 4 fixed non-overlapping windows from your annotated AMR_xx figure
PEAK_WINDOWS = [
    ("M",  "Main Peak (M)",  130.0, 35.0, "#ffd699"),  # [95, 165]
    ("R1", "Ripple 1 (R1)",    5.0, 20.0, "#cce5ff"),  # [-15, 25]
    ("R2", "Ripple 2 (R2)",   42.5, 17.5, "#d4edda"),  # [25, 60]
    ("R3", "Ripple 3 (R3)",   77.5, 17.5, "#f8d7da"),  # [60, 95]
]

# Accepts both new Phase2A_ChiSweep_* and previous no_sat_Under90_* folder names inside chi_sweep_results
FOLDER_PATTERN = re.compile(
    r"^(?:Phase2A_ChiSweep|no_sat_Under90_JointModel_Transport_T0_Canted)_(symmetric_3Q|broken_3Q)_eta(\d+(?:\.\d+)?)_h(\d+(?:\.\d+)?)$"
)


def compute_amr_xx(rxx):
    rxx = np.asarray(rxx, dtype=float)
    avg = float(np.mean(rxx))
    return ((rxx - avg) / avg) * 100.0, avg


def build_periodic_evaluator(thetas_deg, y_vals):
    order = np.argsort(thetas_deg)
    th = np.asarray(thetas_deg, dtype=float)[order]
    y = np.asarray(y_vals, dtype=float)[order]
    mask = np.concatenate([[True], np.diff(th) > 1e-4])
    th, y = th[mask], y[mask]
    if len(th) > 1 and abs((th[-1] - th[0]) - 360.0) < 1e-3:
        th, y = th[:-1], y[:-1]
    th_ext = np.concatenate([th, [th[0] + 360.0]])
    y_ext = np.concatenate([y, [y[0]]])
    if HAS_SCIPY and len(th) >= 4:
        cs = CubicSpline(th_ext, y_ext, bc_type="periodic")
        return lambda q: cs(((np.asarray(q, dtype=float) - th[0]) % 360.0) + th[0])
    return lambda q: np.interp(((np.asarray(q, dtype=float) - th[0]) % 360.0) + th[0], th_ext, y_ext)


def extract_4_window_peaks(thetas_deg, y_vals, step_deg=0.25):
    eval_fn = build_periodic_evaluator(thetas_deg, y_vals)
    out = {}
    for key, _, c, hw, _ in PEAK_WINDOWS:
        lo, hi = c - hw, c + hw
        n_pts = max(21, int(round((hi - lo) / step_deg)) + 1)
        th_grid = np.linspace(lo, hi, n_pts)
        y_grid = eval_fn(th_grid)
        dth = th_grid[1] - th_grid[0]

        interior = [i for i in range(1, n_pts - 1) if y_grid[i] > y_grid[i - 1] and y_grid[i] >= y_grid[i + 1]]
        if not interior:
            out[key] = {"theta": np.nan, "amp": np.nan, "found": False}
            continue

        best_i = max(interior, key=lambda idx: y_grid[idx])
        ym, y0, yp = y_grid[best_i - 1], y_grid[best_i], y_grid[best_i + 1]
        denom = ym - 2.0 * y0 + yp
        delta = float(np.clip(0.5 * (ym - yp) / denom if abs(denom) > 1e-14 else 0.0, -0.5, 0.5))
        out[key] = {
            "theta": float(th_grid[best_i] + delta * dth),
            "amp": float(y0 - 0.25 * (ym - yp) * delta),
            "found": True,
        }
    return out


def compute_fourier_harmonics(thetas_deg, y_vals):
    th_rad = np.deg2rad(thetas_deg)
    cols = [np.ones_like(th_rad)]
    for k in range(1, MAX_HARMONIC + 1):
        cols.append(np.cos(k * th_rad))
        cols.append(np.sin(k * th_rad))
    coeffs, _, _, _ = np.linalg.lstsq(np.column_stack(cols), y_vals, rcond=None)
    harm = {k: float(np.hypot(coeffs[2 * k - 1], coeffs[2 * k])) for k in range(1, MAX_HARMONIC + 1)}
    c2 = harm[2]
    r_non2 = float(np.sqrt(sum(harm[k] ** 2 for k in range(4, MAX_HARMONIC + 1, 2))) / c2) if c2 > 1e-12 else np.nan
    return harm, r_non2


def load_chi_folder(folder):
    data_map = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    opt_keys = [
        "rho_xx", "rho_xy", "sigma_xx", "sigma_yy", "sigma_xy_sym", "sigma_xy_anti",
        "dos_EF", "dos_Ta_EF", "dos_Co_EF", "mean_Sz", "scalar_chirality",
        "mean_cant_angle_deg", "max_cant_angle_deg"
    ]
    for jp in sorted(folder.glob("results_*.json")):
        with open(jp, "r") as f:
            raw = json.load(f)
        meta = raw.get("metadata", {})
        chi = float(meta["chi"]) if "chi" in meta else float(re.search(r"chi(\d+(?:\.\d+)?)", jp.name).group(1))
        phi = float(meta["phi_deg"]) if "phi_deg" in meta else float(re.search(r"phi(\d+(?:\.\d+)?)", jp.name).group(1))
        for res in raw.get("results", []):
            th = round((float(res["theta_deg"]) + THETA_OFFSET_DEG) % 360.0, 4)
            for k in opt_keys:
                if k in res:
                    v = res[k][0] if isinstance(res[k], list) else res[k]
                    data_map[chi][phi][th][k].append(float(v))

    stitched = defaultdict(dict)
    for chi, pdict in data_map.items():
        for phi, tdict in pdict.items():
            thetas = np.array(sorted(tdict.keys()), dtype=float)
            entry = {"theta_deg": thetas}
            for k in opt_keys:
                vals = [np.mean(tdict[th][k]) for th in thetas if k in tdict[th]]
                if len(vals) == len(thetas):
                    entry[k] = np.array(vals, dtype=float)
            if "rho_xx" in entry:
                entry["amr_xx"], entry["rho_xx_avg"] = compute_amr_xx(entry["rho_xx"])
            stitched[chi][phi] = entry
    return stitched


def main():
    if not CHI_ROOT.exists():
        raise FileNotFoundError(f"Phase 2A directory not found: {CHI_ROOT}")

    matched = []
    for item in sorted(CHI_ROOT.iterdir()):
        if item.is_dir():
            m = FOLDER_PATTERN.match(item.name)
            if m:
                matched.append((item, m.group(1), float(m.group(2)), float(m.group(3))))

    if not matched:
        raise FileNotFoundError(f"No Phase 2A chi_sweep folders found inside {CHI_ROOT}")

    plots_dir = CHI_ROOT / "phase2A_plots"
    plots_dir.mkdir(exist_ok=True)
    print(f"Found {len(matched)} Phase 2A folder(s). Saving plots to: {plots_dir}", flush=True)

    for folder, cfg, eta_0, h_0 in matched:
        print(f"\nProcessing Phase 2A folder: {folder.name}", flush=True)
        stitched = load_chi_folder(folder)
        chis = sorted(stitched.keys())
        print(f"  Loaded {len(chis)} chi values: {chis}", flush=True)
        if len(chis) < 2:
            print("  [Skipping] Need at least 2 chi values to plot chi evolution.", flush=True)
            continue

        # Extract 4 peaks and harmonics for every (chi, phi)
        peaks_by_chi_phi = defaultdict(dict)
        harm_by_chi_phi = defaultdict(dict)
        csv_rows = []

        for chi in chis:
            for phi in sorted(stitched[chi].keys()):
                d = stitched[chi][phi]
                pks4 = extract_4_window_peaks(d["theta_deg"], d["amr_xx"])
                h_map, r_non2 = compute_fourier_harmonics(d["theta_deg"], d["amr_xx"])
                peaks_by_chi_phi[chi][phi] = pks4
                harm_by_chi_phi[chi][phi] = (h_map, r_non2)

                row = {
                    "cfg": cfg, "h_0": h_0, "chi": chi, "phi_deg": phi,
                    "R_non2f": round(r_non2, 5),
                    "c2": round(h_map[2], 4), "c4": round(h_map[4], 4),
                    "c6": round(h_map[6], 4), "c8": round(h_map[8], 4),
                }
                for key, _, _, _, _ in PEAK_WINDOWS:
                    row[f"{key}_theta"] = "" if np.isnan(pks4[key]["theta"]) else round(pks4[key]["theta"], 3)
                    row[f"{key}_amp"] = "" if np.isnan(pks4[key]["amp"]) else round(pks4[key]["amp"], 3)
                csv_rows.append(row)

        csv_path = plots_dir / f"phase2A_4peaks_vs_chi_{cfg}_h{h_0}.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
        print(f"  -> Saved {csv_path.name}", flush=True)

        # ---------------------------------------------------------------------
        # PLOT 1: 2D Heatmap AMR_xx(theta, chi) for phi=0 & phi=90 + Tracked Peaks
        # ---------------------------------------------------------------------
        th_grid = np.linspace(0.0, 180.0, 361)
        fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
        for ax, target_phi, title_lbl in [
            (axes[0], 0.0,  r"$\phi = 0^\circ$ (Green / Device B Channel)"),
            (axes[1], 90.0, r"$\phi = 90^\circ$ (Red / Device A Channel)"),
        ]:
            valid_chis = [c for c in chis if target_phi in stitched[c]]
            Z = np.zeros((len(valid_chis), len(th_grid)))
            for i, c in enumerate(valid_chis):
                ev = build_periodic_evaluator(stitched[c][target_phi]["theta_deg"], stitched[c][target_phi]["amr_xx"])
                Z[i, :] = ev(th_grid)

            vmax = float(np.max(np.abs(Z)))
            im = ax.pcolormesh(valid_chis, th_grid, Z.T, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            cb = fig.colorbar(im, ax=ax, pad=0.02)
            cb.set_label(r"AMR$_{xx}$ (%)", fontsize=11)

            for key, lbl, _, _, _ in PEAK_WINDOWS:
                ths_track = [peaks_by_chi_phi[c][target_phi][key]["theta"] % 180.0 for c in valid_chis]
                ax.plot(valid_chis, ths_track, "o-", linewidth=2.0, markersize=4.5,
                        color="yellow" if key == "M" else "lime",
                        markeredgecolor="black", label=lbl)

            ax.set_ylim(0, 180)
            ax.set_yticks(np.arange(0, 181, 30))
            ax.set_xlabel(r"Spin Canting Susceptibility $\chi$ ($h_0 = " + f"{h_0}" + r"$ T)", fontsize=11)
            ax.set_title(title_lbl, fontsize=12, fontweight="bold")
            ax.legend(loc="upper right", fontsize=8.5)

        axes[0].set_ylabel(r"Field Angle $\theta$ (deg) [mod $180^\circ$]", fontsize=11)
        fig.suptitle(
            f"Phase 2A: $\\mathrm{{AMR}}_{{xx}}(\\theta, \\chi)$ Heatmap & 4-Peak Trajectories [{cfg}, $h_0={h_0}$ T]",
            fontsize=13.5, fontweight="bold"
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        p1 = plots_dir / f"Phase2A_Heatmap_AMRxx_vs_Chi_{cfg}_h{h_0}.pdf"
        plt.savefig(p1, dpi=300)
        plt.close()
        print(f"  -> Saved {p1.name}", flush=True)

        # ---------------------------------------------------------------------
        # PLOT 2 & 3: 4-Panel Peak Positions & Amplitudes vs. chi
        # ---------------------------------------------------------------------
        phi_styles = [
            (0.0,  "forestgreen", "o", "-",  r"$\phi = 0^\circ$"),
            (45.0, "purple",      "^", "--", r"$\phi = 45^\circ$"),
            (90.0, "firebrick",   "s", "-",  r"$\phi = 90^\circ$"),
        ]

        # Plot 2: Positions
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
        for ax, (key, lbl, c, hw, _) in zip(axes.flatten(), PEAK_WINDOWS):
            for p_deg, col, mk, ls, p_lbl in phi_styles:
                c_list = [ch for ch in chis if p_deg in peaks_by_chi_phi[ch]]
                ths = [peaks_by_chi_phi[ch][p_deg][key]["theta"] for ch in c_list]
                ax.plot(c_list, ths, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6, label=p_lbl)
            ax.set_ylim(c - hw, c + hw)
            ax.set_ylabel(r"$\theta_{\mathrm{peak}}$ (deg)", fontsize=11)
            ax.set_title(f"{lbl} Position vs. $\\chi$", fontsize=12, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.7)
            ax.legend(loc="best", fontsize=9.5)
        axes[1, 0].set_xlabel(r"Spin Canting Susceptibility $\chi$", fontsize=11)
        axes[1, 1].set_xlabel(r"Spin Canting Susceptibility $\chi$", fontsize=11)
        fig.suptitle(
            f"Phase 2A (Point 3): 4-Peak Positions $\\theta_{{\\mathrm{{peak}}}}(\\chi)$ [{cfg}, $h_0={h_0}$ T]\n"
            f"(Flat = symmetry/eigenstate-pinned; drifting or threshold onset = band edge crossing $E_F$)",
            fontsize=13, fontweight="bold"
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        p2 = plots_dir / f"Phase2A_4Peaks_Position_vs_Chi_{cfg}_h{h_0}.pdf"
        plt.savefig(p2, dpi=300)
        plt.close()
        print(f"  -> Saved {p2.name}", flush=True)

        # Plot 3: Amplitudes
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
        for ax, (key, lbl, _, _, _) in zip(axes.flatten(), PEAK_WINDOWS):
            for p_deg, col, mk, ls, p_lbl in phi_styles:
                c_list = [ch for ch in chis if p_deg in peaks_by_chi_phi[ch]]
                amps = [peaks_by_chi_phi[ch][p_deg][key]["amp"] for ch in c_list]
                ax.plot(c_list, amps, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6, label=p_lbl)
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.9)
            ax.set_ylabel(r"Peak AMR$_{xx}$ (%)", fontsize=11)
            ax.set_title(f"{lbl} Amplitude vs. $\\chi$", fontsize=12, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.7)
            ax.legend(loc="best", fontsize=9.5)
        axes[1, 0].set_xlabel(r"Spin Canting Susceptibility $\chi$", fontsize=11)
        axes[1, 1].set_xlabel(r"Spin Canting Susceptibility $\chi$", fontsize=11)
        fig.suptitle(
            f"Phase 2A (Point 3): 4-Peak Amplitudes vs. $\\chi$ [{cfg}, $h_0={h_0}$ T]",
            fontsize=13, fontweight="bold"
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        p3 = plots_dir / f"Phase2A_4Peaks_Amplitude_vs_Chi_{cfg}_h{h_0}.pdf"
        plt.savefig(p3, dpi=300)
        plt.close()
        print(f"  -> Saved {p3.name}", flush=True)

        # ---------------------------------------------------------------------
        # PLOT 4: Fourier Harmonics Onset vs. chi
        # ---------------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), sharex=True)
        for ax, target_phi in [(ax1, 0.0), (ax2, 90.0)]:
            c_list = [ch for ch in chis if target_phi in harm_by_chi_phi[ch]]
            for k, col, m in [(2, "navy", "o"), (4, "firebrick", "s"), (6, "forestgreen", "^"), (8, "darkorange", "d")]:
                ax.plot(c_list, [harm_by_chi_phi[ch][target_phi][0][k] for ch in c_list],
                        color=col, marker=m, linewidth=2.0, label=f"$|c_{{{k}}}|$ ({k}-fold)")
            ax_r = ax.twinx()
            ax_r.plot(c_list, [harm_by_chi_phi[ch][target_phi][1] for ch in c_list],
                      "k--x", linewidth=1.8, label=r"$R_{\mathrm{non2f}}$ (right)")
            ax_r.set_ylabel(r"Non-2-Fold Ratio $R_{\mathrm{non2f}}$", fontsize=11)
            ax.set_xlabel(r"Spin Canting Susceptibility $\chi$", fontsize=11)
            ax.set_ylabel(r"Fourier Amplitude $|c_k|$ (%)", fontsize=11)
            ax.set_title(f"$\\mathrm{{AMR}}_{{xx}}$ Harmonics ($\\phi={int(target_phi)}^\\circ$)", fontsize=12, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.7)
            l1, lb1 = ax.get_legend_handles_labels()
            l2, lb2 = ax_r.get_legend_handles_labels()
            ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.8)
        fig.suptitle(
            f"Phase 2A: Non-2-Fold Harmonic Onset vs. $\\chi$ [{cfg}, $h_0={h_0}$ T]",
            fontsize=13, fontweight="bold"
        )
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        p4 = plots_dir / f"Phase2A_Harmonics_vs_Chi_{cfg}_h{h_0}.pdf"
        plt.savefig(p4, dpi=300)
        plt.close()
        print(f"  -> Saved {p4.name}", flush=True)

        # ---------------------------------------------------------------------
        # PLOT 5: Microscopic DOS(E_F) & Spin Diagnostics (chi=100 & vs. chi)
        # ---------------------------------------------------------------------
        chi_ref = 100.0 if 100.0 in stitched else chis[-1]
        if 0.0 in stitched[chi_ref] and "dos_EF" in stitched[chi_ref][0.0]:
            dref = stitched[chi_ref][0.0]
            fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

            # (0,0) DOS(E_F) vs theta at chi=100 overlaid with AMR_xx
            ax = axes[0, 0]
            ax.plot(dref["theta_deg"], dref["dos_EF"], "k-", linewidth=2.2, label="Total DOS($E_F$)")
            ax.plot(dref["theta_deg"], dref["dos_Ta_EF"], "b--", linewidth=1.6, label="Ta DOS($E_F$)")
            ax.plot(dref["theta_deg"], dref["dos_Co_EF"], "r:", linewidth=1.8, label="Co DOS($E_F$)")
            ax.set_ylabel(r"DOS($E_F$) (states / eV / area)", fontsize=10.5)
            ax.set_xlabel(r"Field Angle $\theta$ (deg)", fontsize=10.5)
            ax.set_xticks(np.arange(0, 361, 60))
            ax.set_title(f"Orbital-Projected DOS($E_F$) vs. $\\theta$ ($\\chi={int(chi_ref)}$)", fontsize=11.5, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.7)
            ax_r = ax.twinx()
            ax_r.plot(dref["theta_deg"], dref["amr_xx"], color="forestgreen", alpha=0.55, linewidth=1.8, label=r"AMR$_{xx}$ ($\phi=0^\circ$)")
            ax_r.set_ylabel(r"AMR$_{xx}$ (%)", color="forestgreen", fontsize=10.5)
            l1, lb1 = ax.get_legend_handles_labels()
            l2, lb2 = ax_r.get_legend_handles_labels()
            ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.5)

            # (0,1) Spin invariants <Sz>, chi_sc, canting angle vs theta at chi=100
            ax = axes[0, 1]
            ax.plot(dref["theta_deg"], dref["mean_Sz"], "m-", linewidth=2.0, label=r"Net $\langle S_z \rangle$")
            ax.plot(dref["theta_deg"], dref["scalar_chirality"], "c--", linewidth=2.0, label=r"Scalar Chirality $\chi_{\mathrm{sc}}$")
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
            ax.set_xlabel(r"Field Angle $\theta$ (deg)", fontsize=10.5)
            ax.set_ylabel(r"$\langle S_z \rangle$ and $\chi_{\mathrm{sc}}$", fontsize=10.5)
            ax.set_xticks(np.arange(0, 361, 60))
            ax.set_title(f"Spin Invariants & Canting Angle vs. $\\theta$ ($\\chi={int(chi_ref)}$)", fontsize=11.5, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.7)
            ax_r = ax.twinx()
            ax_r.plot(dref["theta_deg"], dref["max_cant_angle_deg"], "k:", linewidth=1.8, label="Max cant angle (deg)")
            ax_r.set_ylabel("Max Canting Angle (deg)", fontsize=10.5)
            l1, lb1 = ax.get_legend_handles_labels()
            l2, lb2 = ax_r.get_legend_handles_labels()
            ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.5)

            # (1,0) Physical canting angle vs chi (at Main Peak angle)
            ax = axes[1, 0]
            c_ok, mean_c_list, max_c_list = [], [], []
            for ch in chis:
                if 0.0 in stitched[ch] and "mean_cant_angle_deg" in stitched[ch][0.0]:
                    c_ok.append(ch)
                    mean_c_list.append(float(np.max(stitched[ch][0.0]["mean_cant_angle_deg"])))
                    max_c_list.append(float(np.max(stitched[ch][0.0]["max_cant_angle_deg"])))
            ax.plot(c_ok, max_c_list, "r-o", linewidth=2.0, label="Max single-spin tilt (deg)")
            ax.plot(c_ok, mean_c_list, "b--s", linewidth=2.0, label="Max lattice-mean tilt (deg)")
            ax.set_xlabel(r"Spin Canting Susceptibility $\chi$", fontsize=10.5)
            ax.set_ylabel("Physical Spin Canting Angle (deg)", fontsize=10.5)
            ax.set_title(r"Physical Spin Tilt Calibration vs. $\chi$", fontsize=11.5, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.7)
            ax.legend(loc="best", fontsize=9.5)

            # (1,1) DOS(E_F) drop at Main Peak vs trough vs chi
            ax = axes[1, 1]
            dos_min_list, dos_max_list = [], []
            for ch in c_ok:
                dos_min_list.append(float(np.min(stitched[ch][0.0]["dos_EF"])))
                dos_max_list.append(float(np.max(stitched[ch][0.0]["dos_EF"])))
            dos_drop_pct = [(1.0 - mn / mx) * 100.0 for mn, mx in zip(dos_min_list, dos_max_list)]
            ax.plot(c_ok, dos_min_list, "k-o", linewidth=2.0, label=r"Min DOS($E_F$) (at Main Peak)")
            ax.plot(c_ok, dos_max_list, "g--s", linewidth=2.0, label=r"Max DOS($E_F$) (in Trough)")
            ax.set_xlabel(r"Spin Canting Susceptibility $\chi$", fontsize=10.5)
            ax.set_ylabel(r"DOS($E_F$) (states / eV / area)", fontsize=10.5)
            ax.set_title(r"Fermi-Level Gapping Strength vs. $\chi$", fontsize=11.5, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.7)
            ax_r = ax.twinx()
            ax_r.plot(c_ok, dos_drop_pct, "r:^", linewidth=2.0, label="DOS collapse (%)")
            ax_r.set_ylabel("DOS Collapse (%)", color="red", fontsize=10.5)
            l1, lb1 = ax.get_legend_handles_labels()
            l2, lb2 = ax_r.get_legend_handles_labels()
            ax.legend(l1 + l2, lb1 + lb2, loc="best", fontsize=8.5)

            fig.suptitle(
                f"Phase 2A Microscopic Proof: DOS($E_F$) Collapse & Spin Invariants [{cfg}, $h_0={h_0}$ T]",
                fontsize=13.5, fontweight="bold"
            )
            plt.tight_layout(rect=[0, 0, 1, 0.94])
            p5 = plots_dir / f"Phase2A_Microscopic_DOS_and_Spin_vs_Chi_{cfg}_h{h_0}.pdf"
            plt.savefig(p5, dpi=300)
            plt.close()
            print(f"  -> Saved {p5.name}", flush=True)

    print("\nPhase 2A plotting complete!", flush=True)


if __name__ == "__main__":
    main()
