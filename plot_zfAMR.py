# -*- coding: utf-8 -*-
import os
import re
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from canonical_params import T_PERP, V_COTA, TAG  # canonical t_perp / V_CoTa (canonical_params.py)
from collections import defaultdict

# --- Default Parameters ---
L_default = 30
J_mult_default = 10

# Regex matching both symmetric_3Q and broken_3Q folders with float or int eta and h
folder_pattern = re.compile(
    r"^no_sat_Under90_JointModel_Transport_T0_Canted_(symmetric_3Q|broken_3Q)_eta(\d+(?:\.\d+)?)_h(\d+(?:\.\d+)?)$"
)
#zfAMR_FC_results/theta_correct_no_sat
# canonical main.py output. The existing runs with the canonical parameters (t_perp 0.065, V_CoTa 0.07)
# live in zfAMR_FC_results/theta_correct_no_sat_under90 and are used when no zfAMR_results_<TAG> exists.
base_dir = Path(f"/home/amsalda/Co3rd_Ta_S2/zfAMR_results_{TAG}")
if not base_dir.exists() and TAG == "tperp0.065_V0.07":
    base_dir = Path("/home/amsalda/Co3rd_Ta_S2/zfAMR_FC_results/theta_correct_no_sat_under90")
matched_dirs = []

for item in sorted(base_dir.iterdir()):
    if item.is_dir():
        match = folder_pattern.match(item.name)
        if match:
            matched_dirs.append((item, match.group(1), match.group(2), match.group(3)))

if not matched_dirs:
    raise FileNotFoundError(
        "No matching 'JointModel_Transport_T0_Canted_(symmetric|broken)_3Q_eta*_h*' folders found in current directory."
    )

print(f"Found {len(matched_dirs)} matching simulation folders.", flush=True)

# --- Iterate Over All Matched Folders ---
for output_dir, cfg_type, eta_str, h_str in matched_dirs:
    print(f"\n{'=' * 70}\nScanning folder: {output_dir.name}\n{'=' * 70}", flush=True)

    json_files = sorted(list(output_dir.glob("results_*.json")))
    if not json_files:
        print(f"  [Skipping] No valid results_*.json files found in {output_dir.name}.", flush=True)
        continue

    # --- Extract and Group Data by (Chi, Phi) Across Chunks ---
    chi_phi_rxx = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    chi_phi_ryy = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    chi_phi_rxy = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    chi_phi_sxx = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    chi_phi_syy = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    chi_phi_sxy = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    chi_phi_sxy_sym = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    chi_phi_sxy_anti = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    L = L_default
    J_mult = J_mult_default
    eta_0 = float(eta_str)
    h_0_label = h_str
    has_explicit_phi = False

    for json_path in json_files:
        with open(json_path, 'r') as f:
            data = json.load(f)

        meta = data.get("metadata", {})
        if "L" in meta:
            L = meta["L"]
        if "J_mult" in meta:
            J_mult = meta["J_mult"]

        # Extract chi from metadata or fallback to filename regex
        if "chi" in meta:
            chi_val = float(meta["chi"])
        else:
            match_chi = re.search(r"chi(\d+(?:\.\d+)?)", json_path.name)
            chi_val = float(match_chi.group(1)) if match_chi else 1.0

        # Extract phi_deg from metadata or filename regex (default 0.0 for legacy files)
        if "phi_deg" in meta:
            phi_val = float(meta["phi_deg"])
            has_explicit_phi = True
        else:
            match_phi = re.search(r"phi(\d+(?:\.\d+)?)", json_path.name)
            if match_phi:
                phi_val = float(match_phi.group(1))
                has_explicit_phi = True
            else:
                phi_val = 0.0

        THETA_OFFSET_DEG = -90.0  # Aligns simulation theta=148 deg peak with experimental theta=58 deg peak
        for res in data.get("results", []):
            th_deg = round((float(res["theta_deg"]) + THETA_OFFSET_DEG) % 360.0, 4)

            rxx_val = res["rho_xx"][0] if isinstance(res["rho_xx"], list) else res["rho_xx"]
            chi_phi_rxx[chi_val][phi_val][th_deg].append(float(rxx_val))

            if "rho_yy" in res:
                ryy_val = res["rho_yy"][0] if isinstance(res["rho_yy"], list) else res["rho_yy"]
                chi_phi_ryy[chi_val][phi_val][th_deg].append(float(ryy_val))

            if "rho_xy" in res:
                rxy_val = res["rho_xy"][0] if isinstance(res["rho_xy"], list) else res["rho_xy"]
                chi_phi_rxy[chi_val][phi_val][th_deg].append(float(rxy_val))
            elif "sigma_xx" in res and "sigma_xy" in res:
                # Fallback for legacy JSONs without explicit rho_xy
                sxx_tmp = float(res["sigma_xx"][0] if isinstance(res["sigma_xx"], list) else res["sigma_xx"])
                sxy_tmp = float(res["sigma_xy"][0] if isinstance(res["sigma_xy"], list) else res["sigma_xy"])
                rxy_fallback = -sxy_tmp / (sxx_tmp ** 2 + sxy_tmp ** 2)
                chi_phi_rxy[chi_val][phi_val][th_deg].append(float(rxy_fallback))

            if "sigma_xx" in res:
                sxx_val = res["sigma_xx"][0] if isinstance(res["sigma_xx"], list) else res["sigma_xx"]
                chi_phi_sxx[chi_val][phi_val][th_deg].append(float(sxx_val))
            if "sigma_yy" in res:
                syy_val = res["sigma_yy"][0] if isinstance(res["sigma_yy"], list) else res["sigma_yy"]
                chi_phi_syy[chi_val][phi_val][th_deg].append(float(syy_val))
            if "sigma_xy" in res:
                sxy_val = res["sigma_xy"][0] if isinstance(res["sigma_xy"], list) else res["sigma_xy"]
                chi_phi_sxy[chi_val][phi_val][th_deg].append(float(sxy_val))
            if "sigma_xy_sym" in res:
                sxy_s_val = res["sigma_xy_sym"][0] if isinstance(res["sigma_xy_sym"], list) else res["sigma_xy_sym"]
                chi_phi_sxy_sym[chi_val][phi_val][th_deg].append(float(sxy_s_val))
            if "sigma_xy_anti" in res:
                sxy_a_val = res["sigma_xy_anti"][0] if isinstance(res["sigma_xy_anti"], list) else res["sigma_xy_anti"]
                chi_phi_sxy_anti[chi_val][phi_val][th_deg].append(float(sxy_a_val))

    # --- Loop Over Each Chi Value and Each Phi Value ---
    for chi_val in sorted(chi_phi_rxx.keys()):
        chi_label = f"{int(chi_val)}" if chi_val.is_integer() else f"{chi_val}"
        stitched_by_phi = {}

        for phi_val in sorted(chi_phi_rxx[chi_val].keys()):
            phi_label = f"{int(phi_val)}" if phi_val.is_integer() else f"{phi_val}"

            # Naming tag: include _phi{phi_label} for new multi-phi runs
            tag = f"chi{chi_label}_phi{phi_label}" if has_explicit_phi else f"chi{chi_label}"

            amr_xx_plot_path = output_dir / f"fAMR_xx_vs_Theta_T0_Canted_3Q_{tag}.pdf"
            amr_xy_plot_path = output_dir / f"fAMR_xy_vs_Theta_T0_Canted_3Q_{tag}.pdf"
            rho_xx_plot_path = output_dir / f"rho_xx_vs_Theta_T0_Canted_3Q_{tag}.pdf"
            rho_xy_plot_path = output_dir / f"rho_xy_vs_Theta_T0_Canted_3Q_{tag}.pdf"
            sigma_plot_path = output_dir / f"sigma_xx_xy_vs_Theta_T0_Canted_3Q_{tag}.pdf"

            theta_to_rxx = chi_phi_rxx[chi_val][phi_val]
            theta_to_rxy = chi_phi_rxy[chi_val][phi_val]
            theta_to_sxx = chi_phi_sxx[chi_val][phi_val]
            theta_to_syy = chi_phi_syy[chi_val][phi_val]
            theta_to_sxy = chi_phi_sxy[chi_val][phi_val]
            theta_to_sxy_sym = chi_phi_sxy_sym[chi_val][phi_val]
            theta_to_sxy_anti = chi_phi_sxy_anti[chi_val][phi_val]

            thetas_deg = []
            rxx_vals = []
            rxy_vals = []
            sxx_vals = []
            syy_vals = []
            sxy_vals = []
            sxy_sym_vals = []
            sxy_anti_vals = []

            for th in sorted(theta_to_rxx.keys()):
                thetas_deg.append(th)
                rxx_vals.append(np.mean(theta_to_rxx[th]))
                if th in theta_to_rxy:
                    rxy_vals.append(np.mean(theta_to_rxy[th]))
                if th in theta_to_sxx:
                    sxx_vals.append(np.mean(theta_to_sxx[th]))
                if th in theta_to_syy:
                    syy_vals.append(np.mean(theta_to_syy[th]))
                if th in theta_to_sxy:
                    sxy_vals.append(np.mean(theta_to_sxy[th]))
                if th in theta_to_sxy_sym:
                    sxy_sym_vals.append(np.mean(theta_to_sxy_sym[th]))
                if th in theta_to_sxy_anti:
                    sxy_anti_vals.append(np.mean(theta_to_sxy_anti[th]))

            thetas_deg = np.array(thetas_deg)
            rxx_vals = np.array(rxx_vals)
            rxy_vals = np.array(rxy_vals)
            sxx_vals = np.array(sxx_vals)
            syy_vals = np.array(syy_vals)
            sxy_vals = np.array(sxy_vals)
            sxy_sym_vals = np.array(sxy_sym_vals)
            sxy_anti_vals = np.array(sxy_anti_vals)

            # Calculate Longitudinal and Transverse AMR (%) at T = 0
            rxx_avg = np.mean(rxx_vals)
            amr_xx_vals = ((rxx_vals - rxx_avg) / rxx_avg) * 100.0

            if len(rxy_vals) == len(thetas_deg):
                rxy_avg = np.mean(rxy_vals)
                denom_xy = abs(rxy_avg) if abs(rxy_avg) > 1e-12 else rxx_avg
                amr_xy_vals = ((rxy_vals - rxy_avg) / denom_xy) * 100.0
            else:
                rxy_avg = 0.0
                amr_xy_vals = np.zeros_like(thetas_deg)

            stitched_by_phi[phi_val] = {
                "thetas_deg": thetas_deg,
                "rxx_vals": rxx_vals,
                "rxy_vals": rxy_vals,
                "amr_xx_vals": amr_xx_vals,
                "amr_xy_vals": amr_xy_vals
            }

            # Check if all 5 graphs already exist for this (chi, phi)
            if (amr_xx_plot_path.exists() and amr_xy_plot_path.exists() and
                    rho_xx_plot_path.exists() and rho_xy_plot_path.exists() and sigma_plot_path.exists()):
                print(f"  [chi={chi_label}, phi={phi_label}] All 5 graphs already exist. Skipping.", flush=True)
                continue

            print(
                f"  [chi={chi_label}, phi={phi_label}] Stitched {len(thetas_deg)} unique angles across [0, 360] deg.",
                flush=True
            )

            # =================================================================
            # PLOT 1: Longitudinal Field-Cooled AMR_xx (%) vs Theta
            # =================================================================
            if not amr_xx_plot_path.exists():
                plt.figure(figsize=(10, 6))

                plt.plot(thetas_deg, amr_xx_vals, marker='o', markersize=5, linewidth=2, color='navy',
                         label=f"T = 0.0 K [{cfg_type}, $\\chi={chi_label}$, $\\phi={phi_label}^\\circ$]")

                plt.title(f"Field-Cooled Longitudinal AMR ($\\rho_{{xx}}$) vs. $\\theta$ at T = 0 K ({cfg_type}, $\\chi={chi_label}$, $\\phi={phi_label}^\\circ$)\n"
                          f"$L={L}$, $\\eta_0={eta_0}$ eV, $J_{{CoTa}}={J_mult} J_{{Co}}$, $h_0={h_0_label}$ T", fontsize=13)
                plt.xlabel("Magnetic Field Angle $\\theta$ Relative to Crystal $a$-Axis (Degrees)", fontsize=12)
                plt.ylabel(r"AMR$_{xx}$ (%) $\left[ \frac{\rho_{xx}(\theta) - \rho_{xx,avg}}{\rho_{xx,avg}} \right]$", fontsize=12)
                plt.xticks(np.arange(0, 361, 45))
                plt.axhline(0, color='black', linewidth=1, linestyle='--')
                plt.grid(True, linestyle=':', alpha=0.7)
                plt.legend(loc='best', fontsize=11)
                plt.tight_layout()

                plt.savefig(amr_xx_plot_path, dpi=300)
                plt.close()
                print(f"  -> Saved {output_dir.name}/{amr_xx_plot_path.name}", flush=True)

            # =================================================================
            # PLOT 2: Transverse (Hall) Field-Cooled AMR_xy (%) vs Theta
            # =================================================================
            if not amr_xy_plot_path.exists() and len(rxy_vals) == len(thetas_deg):
                plt.figure(figsize=(10, 6))

                plt.plot(thetas_deg, amr_xy_vals, marker='o', markersize=5, linewidth=2, color='darkmagenta',
                         label=f"T = 0.0 K [{cfg_type}, $\\chi={chi_label}$, $\\phi={phi_label}^\\circ$]")

                plt.title(f"Field-Cooled Transverse Hall AMR ($\\rho_{{xy}}$) vs. $\\theta$ at T = 0 K ({cfg_type}, $\\chi={chi_label}$, $\\phi={phi_label}^\\circ$)\n"
                          f"$L={L}$, $\\eta_0={eta_0}$ eV, $J_{{CoTa}}={J_mult} J_{{Co}}$, $h_0={h_0_label}$ T", fontsize=13)
                plt.xlabel("Magnetic Field Angle $\\theta$ Relative to Crystal $a$-Axis (Degrees)", fontsize=12)
                plt.ylabel(r"AMR$_{xy}$ (%) $\left[ \frac{\rho_{xy}(\theta) - \rho_{xy,avg}}{|\rho_{xy,avg}|} \right]$", fontsize=12)
                plt.xticks(np.arange(0, 361, 45))
                plt.axhline(0, color='black', linewidth=1, linestyle='--')
                plt.grid(True, linestyle=':', alpha=0.7)
                plt.legend(loc='best', fontsize=11)
                plt.tight_layout()

                plt.savefig(amr_xy_plot_path, dpi=300)
                plt.close()
                print(f"  -> Saved {output_dir.name}/{amr_xy_plot_path.name}", flush=True)

            # =================================================================
            # PLOT 3: Raw Longitudinal Resistivity rho_xx(theta) vs Theta
            # =================================================================
            if not rho_xx_plot_path.exists():
                plt.figure(figsize=(10, 6))

                plt.plot(thetas_deg, rxx_vals, marker='s', markersize=5, linewidth=2, color='firebrick',
                         label=f"$\\rho_{{xx}}(\\theta)$ at T = 0.0 K ({cfg_type}, $\\chi={chi_label}$, $\\phi={phi_label}^\\circ$)")
                plt.axhline(rxx_avg, color='black', linewidth=1, linestyle='--',
                            label=f"$\\rho_{{xx,avg}}$ = {rxx_avg:.5f} ($h/e^2$)")

                plt.title(f"Canted $T=0$ Longitudinal Resistivity $\\rho_{{xx}}(\\theta)$ [{cfg_type}, $\\chi={chi_label}$, $\\phi={phi_label}^\\circ$]\n"
                          f"$L={L}$, $\\eta_0={eta_0}$ eV, $J_{{CoTa}}={J_mult} J_{{Co}}$, $h_0={h_0_label}$ T", fontsize=13)
                plt.xlabel("Magnetic Field Angle $\\theta$ Relative to Crystal $a$-Axis (Degrees)", fontsize=12)
                plt.ylabel(r"$\rho_{xx}$ ($h/e^2$)", fontsize=12)
                plt.xticks(np.arange(0, 361, 45))
                plt.grid(True, linestyle=':', alpha=0.7)
                plt.legend(loc='best', fontsize=11)
                plt.tight_layout()

                plt.savefig(rho_xx_plot_path, dpi=300)
                plt.close()
                print(f"  -> Saved {output_dir.name}/{rho_xx_plot_path.name}", flush=True)

            # =================================================================
            # PLOT 4: Raw Transverse Hall Resistivity rho_xy(theta) vs Theta
            # =================================================================
            if not rho_xy_plot_path.exists() and len(rxy_vals) == len(thetas_deg):
                plt.figure(figsize=(10, 6))

                plt.plot(thetas_deg, rxy_vals, marker='d', markersize=5, linewidth=2, color='teal',
                         label=f"$\\rho_{{xy}}(\\theta)$ at T = 0.0 K ({cfg_type}, $\\chi={chi_label}$, $\\phi={phi_label}^\\circ$)")
                plt.axhline(rxy_avg, color='black', linewidth=1, linestyle='--',
                            label=f"$\\rho_{{xy,avg}}$ = {rxy_avg:.5f} ($h/e^2$)")

                plt.title(f"Canted $T=0$ Transverse Hall Resistivity $\\rho_{{xy}}(\\theta)$ [{cfg_type}, $\\chi={chi_label}$, $\\phi={phi_label}^\\circ$]\n"
                          f"$L={L}$, $\\eta_0={eta_0}$ eV, $J_{{CoTa}}={J_mult} J_{{Co}}$, $h_0={h_0_label}$ T", fontsize=13)
                plt.xlabel("Magnetic Field Angle $\\theta$ Relative to Crystal $a$-Axis (Degrees)", fontsize=12)
                plt.ylabel(r"$\rho_{xy}$ ($h/e^2$)", fontsize=12)
                plt.xticks(np.arange(0, 361, 45))
                plt.grid(True, linestyle=':', alpha=0.7)
                plt.legend(loc='best', fontsize=11)
                plt.tight_layout()

                plt.savefig(rho_xy_plot_path, dpi=300)
                plt.close()
                print(f"  -> Saved {output_dir.name}/{rho_xy_plot_path.name}", flush=True)

            # =================================================================
            # PLOT 5: Conductivity Components (sigma_xx/yy and sigma_xy) vs Theta
            # =================================================================
            if not sigma_plot_path.exists() and len(sxx_vals) == len(thetas_deg) and len(sxy_vals) == len(thetas_deg):
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

                ax1.plot(thetas_deg, sxx_vals, marker='o', markersize=4, linewidth=1.8, color='dodgerblue',
                         label=f"$\\sigma_{{xx}}(\\theta)$ ($\\phi={phi_label}^\\circ$)")
                if len(syy_vals) == len(thetas_deg):
                    ax1.plot(thetas_deg, syy_vals, marker='s', markersize=3.5, linewidth=1.5, linestyle='--',
                             color='royalblue', label=f"$\\sigma_{{yy}}(\\theta)$ ($\\phi={phi_label}^\\circ$)")
                ax1.set_ylabel(r"$\sigma_{xx}, \sigma_{yy}$ ($e^2/h$)", fontsize=12)
                ax1.set_title(f"Canted $T=0$ Conductivity Tensor Components vs. $\\theta$ [{cfg_type}, $\\chi={chi_label}$, $\\phi={phi_label}^\\circ$]\n"
                              f"$L={L}$, $\\eta_0={eta_0}$ eV, $J_{{CoTa}}={J_mult} J_{{Co}}$, $h_0={h_0_label}$ T", fontsize=13)
                ax1.grid(True, linestyle=':', alpha=0.7)
                ax1.legend(loc='upper right', fontsize=10)

                ax2.plot(thetas_deg, sxy_vals, marker='^', markersize=4, linewidth=1.8, color='forestgreen',
                         label=f"$\\sigma_{{xy}}(\\theta)$ Total ($\\phi={phi_label}^\\circ$)")
                if len(sxy_sym_vals) == len(thetas_deg) and len(sxy_anti_vals) == len(thetas_deg):
                    ax2.plot(thetas_deg, sxy_sym_vals, linewidth=1.4, linestyle='--', color='darkorange',
                             label=r"$\sigma_{xy}^{sym}$ (Planar Hall)")
                    ax2.plot(thetas_deg, sxy_anti_vals, linewidth=1.4, linestyle=':', color='purple',
                             label=r"$\sigma_{xy}^{anti}$ (Topological/AHE)")
                ax2.set_xlabel("Magnetic Field Angle $\\theta$ Relative to Crystal $a$-Axis (Degrees)", fontsize=12)
                ax2.set_ylabel(r"$\sigma_{xy}$ ($e^2/h$)", fontsize=12)
                ax2.set_xticks(np.arange(0, 361, 45))
                ax2.grid(True, linestyle=':', alpha=0.7)
                ax2.legend(loc='upper right', fontsize=10)

                plt.tight_layout()
                plt.savefig(sigma_plot_path, dpi=300)
                plt.close()
                print(f"  -> Saved {output_dir.name}/{sigma_plot_path.name}", flush=True)

        # =====================================================================
        # MULTI-PHI OVERLAY PLOTS (C3 SET: 0, 120, 240 & ORTHO SET: 0, 90, 180, 270)
        # =====================================================================
        #("C3_phis_0_120_240", [0.0, 120.0, 240.0]),
        #("Ortho_phis_0_90_180_270", [0.0, 90.0, 180.0, 270.0]),
        #("Variation_near_0_90", [5.0,355.0,85.0,95.0])
        phi_sets = [
            ("under_90_all", [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0])
        ]

        for set_name, target_phis in phi_sets:
            available_phis = [p for p in target_phis if p in stitched_by_phi]
            if len(available_phis) < 2:
                continue

            overlay_path = output_dir / f"NewOverlay_{set_name}_T0_{cfg_type}_chi{chi_label}.pdf"
            #if overlay_path.exists():
            #    continue

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
            for p in available_phis:
                d_phi = stitched_by_phi[p]
                p_lbl = f"{int(p)}" if p.is_integer() else f"{p}"

                if set_name == "under_90_all":
                    frac = float(np.clip(p / 90.0, 0.0, 1.0))
                    # Continuous RGB grading: Blue (0 deg) -> Purple (45 deg) -> Red (90 deg)
                    line_color = (frac, 0.0, 1.0 - frac)
                else:
                    line_color = None

                ax1.plot(d_phi["thetas_deg"], d_phi["amr_xx_vals"], marker='o', markersize=4, linewidth=1.8,
                         color=line_color, label=f"$\\phi = {p_lbl}^\\circ$")
                ax2.plot(d_phi["thetas_deg"], d_phi["amr_xy_vals"], marker='s', markersize=4, linewidth=1.8,
                         color=line_color, label=f"$\\phi = {p_lbl}^\\circ$")

            ax1.set_title(f"Current-Direction ($\\phi$) Survey: AMR$_{{xx}}$ & AMR$_{{xy}}$ vs. Crystal Field Angle $\\theta$\n"
                          f"[{cfg_type}, $\\chi={chi_label}$, $h_0={h_0_label}$ T]", fontsize=13)
            ax1.set_ylabel(r"AMR$_{xx}$ (%)", fontsize=12)
            ax1.axhline(0, color='black', linewidth=1, linestyle='--')
            ax1.grid(True, linestyle=':', alpha=0.7)
            ax1.legend(loc='upper right', fontsize=10)

            ax2.set_xlabel("Magnetic Field Angle $\\theta$ Relative to Crystal $a$-Axis (Degrees)", fontsize=12)
            ax2.set_ylabel(r"AMR$_{xy}$ (%)", fontsize=12)
            ax2.set_xticks(np.arange(0, 361, 45))
            ax2.axhline(0, color='black', linewidth=1, linestyle='--')
            ax2.grid(True, linestyle=':', alpha=0.7)
            ax2.legend(loc='upper right', fontsize=10)

            plt.tight_layout()
            plt.savefig(overlay_path, dpi=300)
            plt.close()
            print(f"  -> Saved Multi-Phi Overlay: {output_dir.name}/{overlay_path.name}", flush=True)

print("\nBatch T=0 Canted multi-folder & multi-phi plotting complete.", flush=True)