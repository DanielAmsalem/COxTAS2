# -*- coding: utf-8 -*-
"""
Dedicated Plotter for Job 1 (Spin-Polarization + Hamiltonian Ablation Study).
Reads ONLY /home/amsalda/Co3rd_Ta_S2/investigations/old_investigations_named_jobs/job1_ablation_spin_results/
and saves all figures into /home/amsalda/Co3rd_Ta_S2/investigations/old_investigations_named_jobs/job1_ablation_spin_results/plots/.
"""
import os
import re
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)  # canonical_params.py lives in the repository root
from canonical_params import T_PERP, V_COTA, TAG  # canonical t_perp / V_CoTa (canonical_params.py)
from collections import defaultdict

ROOT_DIR = Path(f"/home/amsalda/Co3rd_Ta_S2/investigations/old_investigations_named_jobs/job1_ablation_spin_results_{TAG}")
THETA_OFFSET_DEG = 0.0  # Raw simulation frame (green main peak ~126 deg, red ~140 deg)
MAX_HARMONIC = 12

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


def compute_amr_xx(rxx):
    rxx = np.asarray(rxx, dtype=float)
    avg = float(np.mean(rxx))
    if abs(avg) < 1e-18:
        return np.zeros_like(rxx), avg
    return ((rxx - avg) / avg) * 100.0, avg


def compute_amr_xy(rxy, rxx_avg):
    rxy = np.asarray(rxy, dtype=float)
    avg = float(np.mean(rxy))
    denom = abs(avg) if abs(avg) > 1e-12 else max(abs(rxx_avg), 1e-12)
    return ((rxy - avg) / denom) * 100.0, avg


def compute_non2fold_ratio(thetas_deg, y_vals):
    th_rad = np.deg2rad(thetas_deg)
    cols = [np.ones_like(th_rad)]
    for k in range(1, MAX_HARMONIC + 1):
        cols.append(np.cos(k * th_rad))
        cols.append(np.sin(k * th_rad))
    coeffs, _, _, _ = np.linalg.lstsq(np.column_stack(cols), y_vals, rcond=None)
    amps = {k: float(np.hypot(coeffs[2 * k - 1], coeffs[2 * k])) for k in range(1, MAX_HARMONIC + 1)}
    c2 = amps[2]
    r_non2 = float(np.sqrt(sum(amps[k] ** 2 for k in range(4, MAX_HARMONIC + 1, 2))) / c2) if c2 > 1e-9 else 0.0
    return amps, r_non2


def load_all_job1():
    """Returns dict[(variant, h, chi)][phi_deg] = dict of numpy arrays."""
    dataset = defaultdict(dict)
    for folder in sorted(ROOT_DIR.iterdir()):
        if not folder.is_dir() or not folder.name.startswith("Job1_"):
            continue
        for jp in sorted(folder.glob("results_Job1_*.json")):
            with open(jp, "r") as f:
                raw = json.load(f)
            meta = raw["metadata"]
            key = (meta["variant"], float(meta["h_tesla"]), float(meta["chi"]))
            phi = float(meta["phi_deg"])
            rows = raw["results"]
            if not rows:
                continue

            # Apply optional theta offset and sort cleanly on [0, 360)
            for r in rows:
                r["_th"] = round((float(r["theta_deg"]) + THETA_OFFSET_DEG) % 360.0, 4)
            rows.sort(key=lambda r: r["_th"])

            entry = {"theta_deg": np.array([r["_th"] for r in rows], dtype=float)}
            for k in rows[0].keys():
                if k in ("theta_rad", "theta_deg", "_th"):
                    continue
                entry[k] = np.array([float(r[k]) for r in rows], dtype=float)

            entry["amr_xx"], entry["rho_xx_avg"] = compute_amr_xx(entry["rho_xx"])
            entry["amr_xy"], entry["rho_xy_avg"] = compute_amr_xy(entry["rho_xy"], entry["rho_xx_avg"])
            dataset[key][phi] = entry
    return dataset


def plot_spin_and_amr_single(save_path, variant, h_val, chi_val, phi_deg, d):
    chi_lbl = f"{int(chi_val)}" if float(chi_val).is_integer() else f"{chi_val}"
    th = d["theta_deg"]

    fig, axes = plt.subplots(4, 1, figsize=(11.5, 13.5), sharex=True)

    # --- Panel 1: AMR_xx & AMR_xy ---
    ax = axes[0]
    ax.plot(th, d["amr_xx"], color="navy", marker="o", markersize=3.2, linewidth=2.0, label=r"AMR$_{xx}$ (%)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylabel(r"AMR$_{xx}$ (%)", color="navy", fontsize=11)
    ax.tick_params(axis="y", labelcolor="navy")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax_r = ax.twinx()
    ax_r.plot(th, d["amr_xy"], color="darkmagenta", linestyle="--", linewidth=1.6, alpha=0.85, label=r"AMR$_{xy}$ (%)")
    ax_r.set_ylabel(r"AMR$_{xy}$ (%)", color="darkmagenta", fontsize=11)
    ax_r.tick_params(axis="y", labelcolor="darkmagenta")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=9.5)
    ax.set_title(
        f"Job 1: Transport & Spin Polarization vs. $\\theta$ [{variant}, $h_0={h_val}$ T, $\\chi={chi_lbl}$, $\\phi={int(phi_deg)}^\\circ$]",
        fontsize=12.5, fontweight="bold"
    )

    # --- Panel 2: Uniform (Net) Spin Polarization <S_par>, <S_perp>, <S_z> ---
    ax = axes[1]
    ax.plot(th, d["el_net_Sz"], "b-", linewidth=2.2, label=r"Electron net $\langle S_z \rangle$ at $E_F$")
    ax.plot(th, d["el_net_Spar"], "g--", linewidth=1.6, label=r"Electron net $\langle S_\parallel \rangle$ (sym check)")
    ax.plot(th, d["el_net_Sperp"], "r:", linewidth=1.6, label=r"Electron net $\langle S_\perp \rangle$ (sym check)")
    ax.plot(th, d["co_net_Sz"], "k-.", linewidth=1.6, alpha=0.75, label=r"Co classical net $\langle S_z^{\mathrm{Co}} \rangle$")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Uniform Net Spin", fontsize=10.5)
    ax.set_title(r"Uniform Net Spin ($\langle S_\parallel \rangle = \langle S_\perp \rangle = 0$ protected by $T_{3\mathbf{a}_2} R_z(\pi)$ at $B=0$)", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="upper right", fontsize=8.8, ncol=2)

    # --- Panel 3: Local RMS Electron Spin Polarization at E_F + DOS(E_F) ---
    ax = axes[2]
    ax.plot(th, d["el_ta_rms_Sx"], "g-", linewidth=2.0, label=r"Ta $S_x^{\mathrm{RMS}}(E_F)$")
    ax.plot(th, d["el_ta_rms_Sy"], "r-", linewidth=2.0, label=r"Ta $S_y^{\mathrm{RMS}}(E_F)$")
    ax.plot(th, d["el_ta_rms_Sz"], "b-", linewidth=2.0, label=r"Ta $S_z^{\mathrm{RMS}}(E_F)$")
    ax.plot(th, d["co_rms_Sx"], "g--", linewidth=1.2, alpha=0.65, label=r"Co $S_x^{\mathrm{RMS}}$")
    ax.plot(th, d["co_rms_Sy"], "r--", linewidth=1.2, alpha=0.65, label=r"Co $S_y^{\mathrm{RMS}}$")
    ax.plot(th, d["co_rms_Sz"], "b--", linewidth=1.2, alpha=0.65, label=r"Co $S_z^{\mathrm{RMS}}$")
    ax.set_ylabel("Local RMS Spin Pol.", fontsize=10.5)
    ax.set_title(r"Local Staggered Spin Tilting at $E_F$ (Non-Zero $S_x, S_y$ Driven by Kondo) & DOS($E_F$)", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax_r = ax.twinx()
    ax_r.plot(th, d["dos_EF"], "k:", linewidth=2.0, alpha=0.8, label=r"DOS($E_F$)")
    ax_r.set_ylabel(r"DOS($E_F$)", fontsize=10.5)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.2, ncol=3)

    # --- Panel 4: Current-Driven Spin Response Along/Normal to Current J(phi) ---
    ax = axes[3]
    safe_sxx = np.where(np.abs(d["sigma_xx"]) > 1e-12, d["sigma_xx"], 1.0)
    pol_long_z = d["sc_parpar_Sz"] / safe_sxx
    pol_hall_z = d["sc_perppar_Sz"] / safe_sxx
    pol_long_par = d["sc_parpar_Spar"] / safe_sxx
    pol_long_perp = d["sc_parpar_Sperp"] / safe_sxx

    ax.plot(th, pol_long_z, "b-", linewidth=2.0, label=r"Spin-pol current $\sigma_{\parallel\parallel}^{S_z}/\sigma_{\parallel\parallel}$")
    ax.plot(th, pol_hall_z, "c--", linewidth=1.8, label=r"Transverse spin current $\sigma_{\perp\parallel}^{S_z}/\sigma_{\parallel\parallel}$")
    ax.plot(th, pol_long_par, "g:", linewidth=1.4, label=r"$\sigma_{\parallel\parallel}^{S_\parallel}/\sigma_{\parallel\parallel}$ (sym check)")
    ax.plot(th, pol_long_perp, "r:", linewidth=1.4, label=r"$\sigma_{\parallel\parallel}^{S_\perp}/\sigma_{\parallel\parallel}$ (sym check)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Spin Current Ratio", fontsize=10.5)
    ax.set_xlabel(r"Preparation Field Angle $\theta$ (deg)", fontsize=11)
    ax.set_xticks(np.arange(0, 361, 45))
    ax.set_title(r"Current-Driven Spin Response Along ($\parallel$) & Normal ($\perp$) to Current $\mathbf{J}(\phi)$", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.7)

    ax_r = ax.twinx()
    ax_r.plot(th, d["edel_layA_Sz"], color="darkorange", linestyle="-.", linewidth=1.8,
              label=r"Layer-A Edelstein $\delta\langle S_z^{(A)}\rangle / E_\parallel$")
    ax_r.set_ylabel(r"Layer-A $\chi_{z,\parallel}^{(A)}$", color="darkorange", fontsize=10.5)
    ax_r.tick_params(axis="y", labelcolor="darkorange")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.2, ncol=2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_ablation_grids_and_scorecard(ablation_dir, dataset, h_target=40.0, chi_target=100.0):
    base_key = ("full", h_target, chi_target)
    has_base = base_key in dataset

    # --- 1. 3x3 Grid: AMR_xx (phi=0 & phi=90) ---
    fig, axes = plt.subplots(3, 3, figsize=(16.5, 11.5), sharex=True)
    summary_rows = []

    for ax, (var_key, var_title) in zip(axes.flatten(), ABLATION_ORDER):
        k = (var_key, h_target, chi_target)
        if k not in dataset or 0.0 not in dataset[k] or 90.0 not in dataset[k]:
            ax.text(0.5, 0.5, f"Missing data:\n{var_key}", transform=ax.transAxes, ha="center", va="center")
            ax.set_title(var_title, fontsize=11, fontweight="bold")
            continue

        d0 = dataset[k][0.0]
        d90 = dataset[k][90.0]
        th = d0["theta_deg"]

        # Faint dashed full-model baseline behind ablated models
        if has_base and var_key != "full":
            b0 = dataset[base_key][0.0]
            b90 = dataset[base_key][90.0]
            ax.plot(b0["theta_deg"], b0["amr_xx"], color="forestgreen", linestyle=":", linewidth=1.2, alpha=0.4)
            ax.plot(b90["theta_deg"], b90["amr_xx"], color="firebrick", linestyle=":", linewidth=1.2, alpha=0.4)

        ax.plot(th, d0["amr_xx"], color="forestgreen", linewidth=2.0, label=r"$\phi=0^\circ$")
        ax.plot(th, d90["amr_xx"], color="firebrick", linewidth=2.0, label=r"$\phi=90^\circ$")
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)

        ptp0 = float(np.ptp(d0["amr_xx"]))
        ptp90 = float(np.ptp(d90["amr_xx"]))
        _, r_non2_0 = compute_non2fold_ratio(th, d0["amr_xx"])
        _, r_non2_90 = compute_non2fold_ratio(th, d90["amr_xx"])
        ahe_mean = float(np.mean(np.abs(d0["rho_xy_anti"])))
        sxy_rms = float(np.mean(np.hypot(d0["el_ta_rms_Sx"], d0["el_ta_rms_Sy"])))
        sz_rms = float(np.mean(d0["el_ta_rms_Sz"]))

        ax.text(
            0.03, 0.95,
            f"PtP($0^\\circ$)={ptp0:.1f}% | PtP($90^\\circ$)={ptp90:.1f}%\n"
            f"$R_{{\\mathrm{{non2f}}}}$($0^\\circ$)={r_non2_0:.2f} | $\\bar{{\\rho}}_{{xx}}$={d0['rho_xx_avg']:.4f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="gray", alpha=0.88)
        )

        ax.set_title(var_title, fontsize=11, fontweight="bold")
        ax.set_xticks(np.arange(0, 361, 90))
        ax.grid(True, linestyle=":", alpha=0.7)
        if var_key == "full":
            ax.legend(loc="lower right", fontsize=9)

        summary_rows.append({
            "variant": var_key,
            "label": var_title,
            "ptp_amr_xx_phi0_pct": round(ptp0, 3),
            "ptp_amr_xx_phi90_pct": round(ptp90, 3),
            "R_non2f_phi0": round(r_non2_0, 4),
            "R_non2f_phi90": round(r_non2_90, 4),
            "rho_xx_avg_phi0": round(d0["rho_xx_avg"], 6),
            "mean_abs_rho_xy_AHE": round(ahe_mean, 6),
            "mean_Ta_Sxy_RMS": round(sxy_rms, 4),
            "mean_Ta_Sz_RMS": round(sz_rms, 4),
            "mean_DOS_EF": round(float(np.mean(d0["dos_EF"])), 5),
        })

    for ax in axes[2, :]:
        ax.set_xlabel(r"Field Angle $\theta$ (deg)", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"AMR$_{xx}$ (%)", fontsize=11)

    fig.suptitle(
        f"Job 1 Hamiltonian Ablation Study: Longitudinal $\\mathrm{{AMR}}_{{xx}}(\\theta)$ [$h_0={h_target}$ T, $\\chi={int(chi_target)}$]\n"
        f"(Dotted faint lines = Full Model baseline; all non-ablated constants held strictly fixed)",
        fontsize=14, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(ablation_dir / "Ablation_Grid_AMRxx.pdf", dpi=300)
    plt.close()

    # --- 2. 3x3 Grid: Transverse AMR_xy & Antisymmetric AHE ---
    fig, axes = plt.subplots(3, 3, figsize=(16.5, 11.5), sharex=True)
    for ax, (var_key, var_title) in zip(axes.flatten(), ABLATION_ORDER):
        k = (var_key, h_target, chi_target)
        if k not in dataset or 0.0 not in dataset[k] or 90.0 not in dataset[k]:
            ax.set_title(var_title, fontsize=11, fontweight="bold")
            continue
        d0, d90 = dataset[k][0.0], dataset[k][90.0]
        th = d0["theta_deg"]
        ax.plot(th, d0["rho_xy"], color="darkmagenta", linewidth=2.0, label=r"$\rho_{xy}$ ($\phi=0^\circ$)")
        ax.plot(th, d90["rho_xy"], color="teal", linestyle="--", linewidth=1.8, label=r"$\rho_{xy}$ ($\phi=90^\circ$)")
        ax.plot(th, d0["rho_xy_anti"], color="black", linestyle=":", linewidth=1.6, label=r"$\rho_{xy}^{\mathrm{AHE}}$")
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(var_title, fontsize=11, fontweight="bold")
        ax.set_xticks(np.arange(0, 361, 90))
        ax.grid(True, linestyle=":", alpha=0.7)
        if var_key == "full":
            ax.legend(loc="upper right", fontsize=8.5)

    for ax in axes[2, :]:
        ax.set_xlabel(r"Field Angle $\theta$ (deg)", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\rho_{xy}$ ($h/e^2$)", fontsize=11)

    fig.suptitle(
        f"Job 1 Hamiltonian Ablation Study: Transverse Hall $\\rho_{{xy}}(\\theta)$ & AHE [$h_0={h_target}$ T, $\\chi={int(chi_target)}$]",
        fontsize=14, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ablation_dir / "Ablation_Grid_Hall_rho_xy.pdf", dpi=300)
    plt.close()

    # --- 3. Summary Scorecard Bar Chart & CSV ---
    if summary_rows:
        csv_path = ablation_dir / "ablation_summary_table.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

        names = [r["variant"] for r in summary_rows]
        x = np.arange(len(names))
        fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), sharex=True)

        # (0,0) AMR_xx Peak-to-Peak Amplitude
        w_bar = 0.38
        axes[0, 0].bar(x - w_bar / 2, [r["ptp_amr_xx_phi0_pct"] for r in summary_rows], w_bar, color="forestgreen", label=r"$\phi=0^\circ$")
        axes[0, 0].bar(x + w_bar / 2, [r["ptp_amr_xx_phi90_pct"] for r in summary_rows], w_bar, color="firebrick", label=r"$\phi=90^\circ$")
        axes[0, 0].set_ylabel(r"AMR$_{xx}$ Peak-to-Peak (%)")
        axes[0, 0].set_title("1. Longitudinal AMR Amplitude", fontweight="bold")
        axes[0, 0].grid(True, axis="y", linestyle=":", alpha=0.7)
        axes[0, 0].legend()

        # (0,1) Non-2-Fold Harmonic Weight
        axes[0, 1].bar(x - w_bar / 2, [r["R_non2f_phi0"] for r in summary_rows], w_bar, color="navy", label=r"$\phi=0^\circ$")
        axes[0, 1].bar(x + w_bar / 2, [r["R_non2f_phi90"] for r in summary_rows], w_bar, color="darkorange", label=r"$\phi=90^\circ$")
        axes[0, 1].set_ylabel(r"Non-2-Fold Ratio $R_{\mathrm{non2f}}$")
        axes[0, 1].set_title("2. Non-2-Fold Ripple Strength", fontweight="bold")
        axes[0, 1].grid(True, axis="y", linestyle=":", alpha=0.7)
        axes[0, 1].legend()

        # (1,0) Antisymmetric AHE Magnitude
        axes[1, 0].bar(x, [r["mean_abs_rho_xy_AHE"] for r in summary_rows], color="purple")
        axes[1, 0].set_ylabel(r"Mean $|\rho_{xy}^{\mathrm{AHE}}|$ ($h/e^2$)")
        axes[1, 0].set_title("3. Topological / Anomalous Hall Magnitude", fontweight="bold")
        axes[1, 0].grid(True, axis="y", linestyle=":", alpha=0.7)

        # (1,1) Local Ta Electron Spin Tilting (In-plane vs Out-of-plane)
        axes[1, 1].bar(x - w_bar / 2, [r["mean_Ta_Sxy_RMS"] for r in summary_rows], w_bar, color="teal", label=r"Ta $S_{xy}^{\mathrm{RMS}}(E_F)$")
        axes[1, 1].bar(x + w_bar / 2, [r["mean_Ta_Sz_RMS"] for r in summary_rows], w_bar, color="royalblue", label=r"Ta $S_{z}^{\mathrm{RMS}}(E_F)$")
        axes[1, 1].set_ylabel("Mean Local RMS Polarization")
        axes[1, 1].set_title("4. Ta Electron Spin Tilting at $E_F$", fontweight="bold")
        axes[1, 1].grid(True, axis="y", linestyle=":", alpha=0.7)
        axes[1, 1].legend()

        for ax in axes[1, :]:
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=30, ha="right", fontsize=10)

        fig.suptitle(
            f"Job 1 Hamiltonian Ablation Scorecard [$h_0={h_target}$ T, $\\chi={int(chi_target)}$, No Rashba, No Zeeman]",
            fontsize=14, fontweight="bold"
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(ablation_dir / "Ablation_Scorecard.pdf", dpi=300)
        plt.close()


def main():
    if not ROOT_DIR.exists():
        raise FileNotFoundError(f"Job 1 directory not found: {ROOT_DIR}")

    dataset = load_all_job1()
    if not dataset:
        raise FileNotFoundError(f"No results_Job1_*.json files found in {ROOT_DIR}")

    spin_dir = ROOT_DIR / "plots" / "spin_vs_AMR"
    ablation_dir = ROOT_DIR / "plots" / "ablation_summary"
    spin_dir.mkdir(parents=True, exist_ok=True)
    ablation_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(dataset)} Job 1 (variant, h, chi) runs.", flush=True)

    # 1. Generate 4-panel Spin + AMR plots for phi=0 and phi=90 on every run
    for (variant, h_val, chi_val), phi_dict in sorted(dataset.items()):
        chi_lbl = f"{int(chi_val)}" if float(chi_val).is_integer() else f"{chi_val}"
        for phi_deg in (0.0, 90.0):
            if phi_deg not in phi_dict:
                continue
            out_p = spin_dir / f"SpinPol_and_AMR_{variant}_h{h_val}_chi{chi_lbl}_phi{int(phi_deg)}.pdf"
            plot_spin_and_amr_single(out_p, variant, h_val, chi_val, phi_deg, phi_dict[phi_deg])
            print(f"  -> Saved {out_p.name}", flush=True)

    # 2. Generate 3x3 Ablation Comparison Grids & Scorecard at flagship h=40 T, chi=100
    plot_ablation_grids_and_scorecard(ablation_dir, dataset, h_target=40.0, chi_target=100.0)
    print(f"  -> Saved Ablation Grids, Scorecard & CSV in {ablation_dir}", flush=True)
    print("\nJob 1 plotting complete!", flush=True)


if __name__ == "__main__":
    main()
