# -*- coding: utf-8 -*-
"""
Job 4 plotter: t_perp scan of the canonical model (canonical V_CoTa, h = 40 T, chi = 100)
and the kz-resolved (Gauss-Legendre) transport average with t_perp(kz=0) = 0.15 eV.

Reads   <ROOT>/Job4_tperp*/results_Job4_*_phi*.json   (ROOT defaults to the cluster path below;
        an alternative ROOT can be passed as the first command-line argument)
Writes  <ROOT>/plots/
  Job4_AMR_vs_tperp.pdf         AMR_xx(theta) for every t_perp at phi = 0 and 90 deg
  Job4_Diagnostics_vs_tperp.pdf peak-to-peak, main-peak angle, shape correlation with t_perp = 0.065,
                                <rho_xx>, DOS_Ta / DOS_Co at E_F, band filling n_Ta / n_Co
  Job4_kz_average.pdf           kz-averaged AMR vs canonical (0.065) and uniform 0.15
  job4_tperp_summary.csv        the numbers behind the diagnostics (+ one 'kz_avg' row)

Conventions: AMR_xx = (rho - <rho>) / <rho> (as investigation1_plot.py); raw simulation theta (no offset).
kz average: sigma_bulk = sum_i w_i sigma_2D(t_i) over the Gauss-Legendre nodes stored in the JSON
metadata (weights sum to 1), then rho = sigma^-1 -- conductivities add, resistivities do not.
"""
import sys
import csv
import json
from pathlib import Path
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)  # canonical_params.py lives in the repository root
from canonical_params import T_PERP, V_COTA, TAG  # canonical t_perp / V_CoTa (canonical_params.py)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(f"/home/amsalda/Co3rd_Ta_S2/investigations/old_investigations_named_jobs/job4_tperp_scan_results_V{V_COTA:g}")
REF_TPERP = 0.065          # canonical bare t_perp
UNIFORM_TPERP = 0.15       # measured kz = 0 value, used uniformly (for comparison only)
PHIS = (0.0, 90.0)


def load_scan(root):
    """Return {t_perp: {"meta": metadata, phi: arrays}}."""
    data = {}
    for folder in sorted(root.glob("Job4_tperp*")):
        if not folder.is_dir():
            continue
        for jp in sorted(folder.glob("results_Job4_*_phi*.json")):
            with open(jp) as f:
                J = json.load(f)
            md = J["metadata"]
            tp = round(float(md["t_perp"]), 6)
            phi = float(md["phi_deg"])
            R = sorted(J["results"], key=lambda r: r["theta_deg"])
            entry = data.setdefault(tp, {"meta": md})
            entry[phi] = {
                "theta": np.array([r["theta_deg"] for r in R]),
                "S": np.array([[[r["sigma_xx"], r["sigma_xy"]], [r["sigma_yx"], r["sigma_yy"]]] for r in R]),
                "rho_xx": np.array([r["rho_xx"] for r in R]),
                "dos_Ta": np.array([r["dos_Ta_EF"] for r in R]),
                "dos_Co": np.array([r["dos_Co_EF"] for r in R]),
                "n_Ta": np.array([r.get("n_Ta_per_site", np.nan) for r in R]),
                "n_Co": np.array([r.get("n_Co_per_site", np.nan) for r in R]),
            }
    return data


def rho_xx_from_sigma(S):
    det = S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] * S[:, 1, 0]
    return S[:, 1, 1] / det


def amr(r):
    return 100.0 * (r - r.mean()) / r.mean()


def shape_corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    if not ROOT_DIR.exists():
        raise FileNotFoundError(f"Job 4 directory not found: {ROOT_DIR}")
    data = load_scan(ROOT_DIR)
    tps = sorted(tp for tp, d in data.items() if all(phi in d for phi in PHIS))
    if not tps:
        raise FileNotFoundError(f"No complete results_Job4_*_phi0/phi90 JSON sets found in {ROOT_DIR}")
    missing = sorted(set(data) - set(tps))
    if missing:
        print(f"[Warning] incomplete t_perp folders skipped: {missing}", flush=True)
    print(f"Loaded t_perp values: {tps}", flush=True)

    plot_dir = ROOT_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    md0 = data[tps[0]]["meta"]
    v_cota = float(md0["active_params"]["V_CoTa"])
    gl_nodes = [round(float(t), 6) for t in md0.get("kz_gl_nodes", [])]
    gl_weights = [float(w) for w in md0.get("kz_gl_weights", [])]
    ref_ok = REF_TPERP in tps

    # ---------------- Figure 1: AMR(theta) for all t_perp ----------------
    cmap = plt.get_cmap("viridis")
    tmax = max(tps) if max(tps) > 0 else 1.0
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
    for ax, phi in zip(axes, PHIS):
        for tp in tps:
            d = data[tp][phi]
            is_ref = abs(tp - REF_TPERP) < 1e-9
            ax.plot(d["theta"], amr(d["rho_xx"]),
                    color="black" if is_ref else cmap(tp / tmax),
                    lw=2.6 if is_ref else 1.4, ls="--" if is_ref else "-",
                    label=f"$t_\\perp$={tp:.4f}" + (" (canonical)" if is_ref else ""))
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_xlim(0, 360)
        ax.set_xticks(np.arange(0, 361, 45))
        ax.set_xlabel(r"Simulation $\theta$ (deg)")
        ax.set_title(f"$\\phi = {int(phi)}^\\circ$", fontweight="bold")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(r"AMR$_{xx}$ (%)")
    axes[1].legend(fontsize=8, ncol=2, loc="upper right")
    fig.suptitle(rf"Job 4: zfAMR vs. interlayer hopping $t_\perp$ ($V_{{\mathrm{{CoTa}}}}={v_cota:g}$ eV, $h_0=40$ T, $\chi=100$)",
                 fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(plot_dir / "Job4_AMR_vs_tperp.pdf", dpi=300)
    plt.close(fig)

    # ---------------- Diagnostics table ----------------
    rows = []
    for tp in tps:
        row = {"t_perp": tp, "is_kz_gl_node": tp in gl_nodes}
        for phi in PHIS:
            d = data[tp][phi]
            a = amr(d["rho_xx"])
            tag = int(phi)
            row[f"ptp_amr_phi{tag}_pct"] = round(float(np.ptp(a)), 3)
            row[f"main_peak_deg_phi{tag}"] = round(float(d["theta"][np.argmax(a)]), 2)
            row[f"corr_with_ref_phi{tag}"] = (round(shape_corr(a, amr(data[REF_TPERP][phi]["rho_xx"])), 4)
                                              if ref_ok else float("nan"))
        d0 = data[tp][0.0]
        row.update({
            "rho_xx_mean_phi0": round(float(np.mean(d0["rho_xx"])), 6),
            "dos_Ta_EF_mean": round(float(np.mean(d0["dos_Ta"])), 5),
            "dos_Co_EF_mean": round(float(np.mean(d0["dos_Co"])), 5),
            "n_Ta_per_site_mean": round(float(np.nanmean(d0["n_Ta"])), 6),
            "n_Co_per_site_mean": round(float(np.nanmean(d0["n_Co"])), 6),
        })
        rows.append(row)

    # ---------------- kz average ----------------
    kz_row = None
    have_nodes = gl_nodes and all(t in data and all(p in data[t] for p in PHIS) for t in gl_nodes)
    if have_nodes:
        kz = {}
        for phi in PHIS:
            S = sum(w * data[t][phi]["S"] for w, t in zip(gl_weights, gl_nodes))
            kz[phi] = rho_xx_from_sigma(S)
        kz_row = {"t_perp": "kz_avg(t0=%.3f)" % float(md0.get("kz_tperp0", UNIFORM_TPERP)), "is_kz_gl_node": ""}
        for phi in PHIS:
            a = amr(kz[phi])
            tag = int(phi)
            kz_row[f"ptp_amr_phi{tag}_pct"] = round(float(np.ptp(a)), 3)
            kz_row[f"main_peak_deg_phi{tag}"] = round(float(data[gl_nodes[0]][phi]["theta"][np.argmax(a)]), 2)
            kz_row[f"corr_with_ref_phi{tag}"] = (round(shape_corr(a, amr(data[REF_TPERP][phi]["rho_xx"])), 4)
                                                 if ref_ok else float("nan"))
        kz_row["rho_xx_mean_phi0"] = round(float(np.mean(kz[0.0])), 6)

        fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
        for ax, phi in zip(axes, PHIS):
            th = data[gl_nodes[0]][phi]["theta"]
            a_kz = amr(kz[phi])
            ax.plot(th, a_kz, color="crimson", lw=2.6,
                    label=f"kz-average, $t_\\perp(0)$={md0.get('kz_tperp0', UNIFORM_TPERP)} (ptp {np.ptp(a_kz):.1f}%)")
            if ref_ok:
                a_ref = amr(data[REF_TPERP][phi]["rho_xx"])
                ax.plot(data[REF_TPERP][phi]["theta"], a_ref, color="black", lw=2.0, ls="--",
                        label=f"canonical $t_\\perp$=0.065 (ptp {np.ptp(a_ref):.1f}%; corr {shape_corr(a_kz, a_ref):.2f})")
            if UNIFORM_TPERP in data:
                a_u = amr(data[UNIFORM_TPERP][phi]["rho_xx"])
                ax.plot(data[UNIFORM_TPERP][phi]["theta"], a_u, color="steelblue", lw=1.6,
                        label=f"uniform $t_\\perp$=0.15 (ptp {np.ptp(a_u):.1f}%)")
            ax.axhline(0, color="gray", lw=0.6)
            ax.set_xlim(0, 360)
            ax.set_xticks(np.arange(0, 361, 45))
            ax.set_xlabel(r"Simulation $\theta$ (deg)")
            ax.set_title(f"$\\phi = {int(phi)}^\\circ$", fontweight="bold")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8.5, loc="upper right")
        axes[0].set_ylabel(r"AMR$_{xx}$ (%)")
        fig.suptitle(r"kz-resolved transport: $\sigma_{\mathrm{bulk}}=\sum_i w_i\,\sigma_{2D}(t_\perp(0)\cos u_i)$ "
                     r"(5-pt Gauss-Legendre, $u=k_zc/2$)", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(plot_dir / "Job4_kz_average.pdf", dpi=300)
        plt.close(fig)
    else:
        print("[Info] Not all Gauss-Legendre nodes are present yet; skipping the kz average.", flush=True)

    # ---------------- Figure 2: diagnostics vs t_perp ----------------
    t_arr = np.array([r["t_perp"] for r in rows])
    gl_mask = np.array([r["is_kz_gl_node"] for r in rows], dtype=bool)

    def mark(ax, y, color, label):
        ax.plot(t_arr, y, "-", color=color, lw=1.5, label=label)
        ax.plot(t_arr[~gl_mask], y[~gl_mask], "o", color=color, ms=6)
        ax.plot(t_arr[gl_mask], y[gl_mask], "D", color=color, ms=6, mfc="white")

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    specs = [
        (axes[0, 0], "ptp_amr_phi{}_pct", "AMR$_{xx}$ peak-to-peak (%)", "1. AMR amplitude"),
        (axes[0, 1], "main_peak_deg_phi{}", r"main-peak $\theta$ (deg)", "2. Main-peak position"),
        (axes[0, 2], "corr_with_ref_phi{}", r"corr(AMR, AMR$_{t_\perp=0.065}$)", "3. Shape vs canonical"),
    ]
    for ax, key, ylab, title in specs:
        for phi, col in zip(PHIS, ("forestgreen", "firebrick")):
            mark(ax, np.array([r[key.format(int(phi))] for r in rows], dtype=float), col, f"$\\phi={int(phi)}^\\circ$")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontweight="bold")
    mark(axes[1, 0], np.array([r["rho_xx_mean_phi0"] for r in rows]), "navy", r"$\langle\rho_{xx}\rangle$ ($\phi=0$)")
    axes[1, 0].set_ylabel(r"$\langle\rho_{xx}\rangle_\theta$")
    axes[1, 0].set_title("4. Mean resistivity", fontweight="bold")
    mark(axes[1, 1], np.array([r["dos_Ta_EF_mean"] for r in rows]), "darkorange", r"DOS$_{\mathrm{Ta}}(E_F)$")
    ax_r = axes[1, 1].twinx()
    ax_r.plot(t_arr, [r["dos_Co_EF_mean"] for r in rows], "s--", color="purple", ms=5, label=r"DOS$_{\mathrm{Co}}(E_F)$")
    ax_r.set_ylabel(r"DOS$_{\mathrm{Co}}(E_F)$", color="purple")
    axes[1, 1].set_ylabel(r"DOS$_{\mathrm{Ta}}(E_F)$", color="darkorange")
    axes[1, 1].set_title("5. Fermi-level DOS (Lifshitz indicator)", fontweight="bold")
    mark(axes[1, 2], np.array([r["n_Ta_per_site_mean"] for r in rows]), "teal", r"$n_{\mathrm{Ta}}$ / site")
    ax_r2 = axes[1, 2].twinx()
    ax_r2.plot(t_arr, [r["n_Co_per_site_mean"] for r in rows], "s--", color="saddlebrown", ms=5)
    ax_r2.set_ylabel(r"$n_{\mathrm{Co}}$ / site", color="saddlebrown")
    axes[1, 2].set_ylabel(r"$n_{\mathrm{Ta}}$ / site", color="teal")
    axes[1, 2].set_title("6. Band filling at T = 0", fontweight="bold")
    for ax in axes.flatten():
        ax.set_xlabel(r"$t_\perp$ (eV)")
        ax.axvline(REF_TPERP, color="black", ls=":", lw=1)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(r"Job 4 diagnostics vs. $t_\perp$  (filled = extra points, open diamonds = kz Gauss-Legendre nodes; "
                 r"dotted line = canonical 0.065)", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(plot_dir / "Job4_Diagnostics_vs_tperp.pdf", dpi=300)
    plt.close(fig)

    # ---------------- CSV ----------------
    out_rows = rows + ([kz_row] if kz_row else [])
    fields = list(rows[0].keys())
    with open(plot_dir / "job4_tperp_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"Saved plots and job4_tperp_summary.csv to {plot_dir}", flush=True)


if __name__ == "__main__":
    main()
