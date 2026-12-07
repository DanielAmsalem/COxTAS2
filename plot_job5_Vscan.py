# -*- coding: utf-8 -*-
"""
Job 5 / Job 6 plotter: choose V_CoTa by looking at ARPES and zfAMR side by side.

  python plot_job5_Vscan.py            # Job 5: V_CoTa scan at the canonical mu_Co
  python plot_job5_Vscan.py --job 6    # Job 6: V_CoTa scan at a fixed dressed Co level (mu_Co re-tuned)

Reads (N = 5 or 6)
  AMR    <AMR_ROOT>/JobN_V*/results_JobN_V*_phi{0,90}.json   (job5_Vscan_AMR.py / job6_dressedCo_AMR.py)
  ARPES  <ARPES_ROOT>/JobN_V*/ARPES_V*_h0_ref.npz             (job5_Vscan_ARPES.py / job6_dressedCo_ARPES.py)
Writes <AMR_ROOT>/plots/
  JobN_decision_sheet.pdf   one row per V_CoTa: A(k, E_F) | 0 / 60 / 120 deg cuts | AMR phi=0 | AMR phi=90
  JobN_ARPES_vs_V.pdf       large ARPES panels per V_CoTa, one colour scale for all rows: A(k, E_F),
                            Co-only A_Co(k, E_F) (Job 6 only), zoom on one K_Co corner, 0 deg cut
  JobN_AMR_vs_V.pdf         AMR_xx(theta) for every V_CoTa at phi = 0 and 90 deg (+ experiment)
  JobN_metrics_vs_V.pdf     peak-to-peak, main-peak angle, shape correlation, <rho_xx>, DOS(E_F), filling
  jobN_Vscan_summary.csv    (Job 6 adds mu_Co from the AMR and ARPES runs; they must agree)

Experimental overlay (optional; keep the experimental files outside the repository):
  python plot_job5_Vscan.py --exp-phi0 deviceA.csv --exp-phi90 deviceB.csv [--theta-offset -90]
  Each file has two columns, angle (deg) and resistance (any units); comma, semicolon or whitespace
  separated; '#' comments and non-numeric header lines are skipped; 0 and 360 deg are merged.
  Curves are compared as AMR = (R - <R>) / <R>. Model angles are drawn in the experimental frame
  theta_exp = theta_sim + offset (default -90, the convention of plot_zfAMR.py: sim 148 <-> exp 58 deg).
  With experiment: Pearson correlation and RMS difference vs experiment per V_CoTa.
  Without: shape correlation vs the reference V_CoTa (default 0.07 eV, the original AMR fits).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from canonical_params import T_PERP, T_CO, CO_TAG

T1 = 0.7  # t_Ta_intra, for V / t1 labels
CUT_COLORS = {"0": "#FFD700", "60": "#00FFFF", "120": "#00FF00"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", type=int, choices=(5, 6), default=5, help="5: canonical mu_Co; 6: dressed Co level")
    ap.add_argument("--amr-root", default=None, help="default: the job's AMR results folder on the cluster")
    ap.add_argument("--arpes-root", default=None, help="default: the job's ARPES results folder on the cluster")
    ap.add_argument("--exp-phi0", default=None, help="experimental zfAMR for current along phi = 0")
    ap.add_argument("--exp-phi90", default=None, help="experimental zfAMR for current along phi = 90 deg")
    ap.add_argument("--theta-offset", type=float, default=-90.0, help="theta_exp = theta_sim + offset (deg)")
    ap.add_argument("--ref-v", type=float, default=0.07, help="reference V_CoTa when no experiment is given")
    args = ap.parse_args()
    base = "/home/amsalda/Co3rd_Ta_S2"
    names = {5: ("job5_Vscan_AMR_results", "job5_Vscan_ARPES_results"),
             6: ("job6_dressedCo_AMR_results", "job6_dressedCo_ARPES_results")}[args.job]
    sfx = f"_tperp{T_PERP:g}_{CO_TAG}" if args.job == 5 else f"_tperp{T_PERP:g}_tCo{abs(T_CO):g}"
    args.amr_root = args.amr_root or f"{base}/{names[0]}{sfx}"
    args.arpes_root = args.arpes_root or f"{base}/{names[1]}{sfx}"
    return args


def amr(r):
    r = np.asarray(r, dtype=float)
    return 100.0 * (r - r.mean()) / r.mean()


def pearson(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def v_from_name(name):
    # "Job5_V0.0700" -> 0.07
    return round(float(name.split("_V", 1)[1]), 6)


def load_amr(root, job=5):
    out = {}
    for folder in sorted(root.glob(f"Job{job}_V*")):
        if not folder.is_dir():
            continue
        for jp in sorted(folder.glob(f"results_Job{job}_*_phi*.json")):
            with open(jp) as f:
                J = json.load(f)
            md = J["metadata"]
            v = round(float(md.get("V_CoTa", md["active_params"]["V_CoTa"])), 6)
            phi = float(md["phi_deg"])
            R = sorted(J["results"], key=lambda r: r["theta_deg"])
            e = out.setdefault(v, {"meta": md, "mu_Co": float(md.get("mu_Co", md["active_params"]["mu_Co"]))})
            e[phi] = {
                "theta": np.array([r["theta_deg"] for r in R]),
                "rho_xx": np.array([r["rho_xx"] for r in R]),
                "dos_Ta": np.array([r["dos_Ta_EF"] for r in R]),
                "dos_Co": np.array([r["dos_Co_EF"] for r in R]),
                "n_Ta": np.array([r.get("n_Ta_per_site", np.nan) for r in R]),
                "n_Co": np.array([r.get("n_Co_per_site", np.nan) for r in R]),
            }
    return {v: e for v, e in out.items() if 0.0 in e and 90.0 in e}


def load_arpes(root, job=5):
    out = {}
    for f in sorted(root.glob(f"Job{job}_V*/ARPES_V*_h0_ref.npz")):
        with np.load(f) as d:
            v = round(float(d["V_CoTa"]), 6) if "V_CoTa" in d.files else v_from_name(f.parent.name)
            out[v] = {k: np.array(d[k]) for k in d.files}
    return out


def load_exp(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.split("#")[0].strip()
            if not line:
                continue
            parts = line.replace(",", " ").replace(";", " ").split()
            try:
                th, r = float(parts[0]), float(parts[1])
            except (ValueError, IndexError):
                continue  # header or malformed line
            rows.append((round(th % 360.0, 6), r))
    if not rows:
        raise ValueError(f"No numeric (angle, resistance) rows found in {path}")
    arr = np.array(rows)
    th_u = np.unique(arr[:, 0])
    r_u = np.array([arr[arr[:, 0] == t, 1].mean() for t in th_u])
    return th_u, amr(r_u)


def model_in_exp_frame(theta_sim, values, offset):
    th = (theta_sim + offset) % 360.0
    order = np.argsort(th)
    return th[order], values[order]


K_CO = 4.0 * np.pi / (3.0 * np.sqrt(3.0))   # |K_Co|: corner of the sqrt3 x sqrt3 Co Brillouin zone (a = 1)


def plot_arpes_vs_v(P, A, J, ref_v, plot_dir):
    """Large ARPES panels per V_CoTa with ONE colour scale per column, so that weight moving between
    rows (e.g. the gamma pockets emptying as the Co level rises) is visible directly."""
    vs = sorted(P)
    has_co = all("A_2D_Co" in P[v] for v in vs)
    cols = ["A(k, E_F), ARPES weights", "zoom: one K_Co corner"] + (["Co-only A_Co(k, E_F)"] if has_co else []) \
        + ["0 deg cut K_Co - M_Co - K'_Co"]
    vmax2 = max(np.percentile(P[v]["A_2D"], 99.7) for v in vs)
    vmaxc = max(np.percentile(P[v]["A_2D_Co"], 99.7) for v in vs) if has_co else None
    vmax1 = max(np.percentile(P[v]["A_0"], 99.8) for v in vs)
    hx = K_CO * np.cos(np.deg2rad(np.arange(30, 391, 60)))
    hy = K_CO * np.sin(np.deg2rad(np.arange(30, 391, 60)))
    fig, axes = plt.subplots(len(vs), len(cols), figsize=(3.9 * len(cols), 3.6 * len(vs)), squeeze=False)
    for r_i, v in enumerate(vs):
        d = P[v]
        ext = [float(d["kx_vals"][0]), float(d["kx_vals"][-1]), float(d["ky_vals"][0]), float(d["ky_vals"][-1])]
        maps = [(d["A_2D"], vmax2, None), (d["A_2D"], vmax2, (0.6, 3.6, -0.3, 2.7))]
        if has_co:
            maps.append((d["A_2D_Co"], vmaxc, None))
        for c, (img, vm, zoom) in enumerate(maps):
            ax = axes[r_i, c]
            ax.imshow(img, origin="lower", extent=ext, cmap="magma", vmin=0, vmax=vm, interpolation="nearest")
            ax.plot(hx, hy, color="cyan", ls="--", lw=0.6)
            if zoom:
                ax.set_xlim(zoom[0], zoom[1])
                ax.set_ylim(zoom[2], zoom[3])
            ax.set_aspect("equal")
        ax = axes[r_i, -1]
        K_DIST, E_GRID = np.meshgrid(d["k_dist"], d["E_vals"], indexing="ij")
        ax.pcolormesh(K_DIST, E_GRID, d["A_0"], shading="auto", cmap="magma", vmin=0, vmax=vmax1, rasterized=True)
        ax.axhline(0.0, color="white", ls=":", lw=0.7)
        ax.set_ylim(-0.15, 0.2)
        n_half = len(d["k_dist"]) // 2
        ax.set_xticks([d["k_dist"][0], d["k_dist"][n_half], d["k_dist"][-1]])
        ax.set_xticklabels([r"$K_{Co}$", r"$M_{Co}$", r"$K'_{Co}$"])
        ax.set_ylabel("E (eV)")
        lab = f"V_CoTa = {v:g} eV"
        mu_v = float(d["mu_Co"]) if "mu_Co" in d else (A[v]["mu_Co"] if v in A else None)
        if mu_v is not None:
            lab += f"\nmu_Co = {mu_v:.4f}"
        if v in A and np.any(np.isfinite(A[v][0.0]["n_Co"])):
            lab += f"\n<n_Co> = {np.nanmean(A[v][0.0]['n_Co']):.3f} (h=40 T)"
        axes[r_i, 0].set_ylabel(lab, fontsize=9, fontweight="bold")
        if r_i == 0:
            for c, t in enumerate(cols):
                axes[r_i, c].set_title(t, fontsize=10, fontweight="bold")
    what = "canonical mu_Co" if J == 5 else "mu_Co re-tuned to the V = 0 Co filling"
    fig.suptitle(f"Job {J}: ARPES at h = 0 vs. V_CoTa ({what}); one colour scale per column", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(plot_dir / f"Job{J}_ARPES_vs_V.pdf", dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    amr_root, arpes_root = Path(args.amr_root), Path(args.arpes_root)
    J = args.job
    A = load_amr(amr_root, J) if amr_root.exists() else {}
    P = load_arpes(arpes_root, J) if arpes_root.exists() else {}
    if not A and not P:
        raise FileNotFoundError(f"No Job {J} results found in {amr_root} or {arpes_root}")
    vs = sorted(set(A) | set(P))
    print(f"V_CoTa values: AMR {sorted(A)} | ARPES {sorted(P)}", flush=True)
    plot_dir = (amr_root if amr_root.exists() else arpes_root) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    exp = {}
    for phi, path in ((0.0, args.exp_phi0), (90.0, args.exp_phi90)):
        if path:
            exp[phi] = load_exp(path)
            print(f"Experiment phi={int(phi)}: {len(exp[phi][0])} angles from {path}", flush=True)
    off = args.theta_offset
    frame_lbl = (r"$\theta$ (experimental frame: $\theta_{\mathrm{sim}}%+g^\circ$)" % off) if off else r"Simulation $\theta$ (deg)"

    # AMR curves in the experimental frame
    curves = {v: {phi: model_in_exp_frame(A[v][phi]["theta"], amr(A[v][phi]["rho_xx"]), off) for phi in (0.0, 90.0)}
              for v in A}
    allv = [c[1] for v in curves for c in curves[v].values()] + [e[1] for e in exp.values()]
    ylo, yhi = (min(map(np.min, allv)), max(map(np.max, allv))) if allv else (-1, 1)
    pad = 0.08 * (yhi - ylo + 1e-12)
    ylim = (ylo - pad, yhi + pad)

    # ---------------- metrics ----------------
    ref_v = min(A, key=lambda v: abs(v - args.ref_v)) if A else None
    rows = []
    for v in sorted(A):
        row = {"V_CoTa": v, "V_over_t1": round(v / T1, 4),
               "corr_reference": "experiment" if exp else f"V_CoTa={ref_v:g}"}
        for phi in (0.0, 90.0):
            tag = int(phi)
            th, a = curves[v][phi]
            row[f"ptp_amr_phi{tag}_pct"] = round(float(np.ptp(a)), 3)
            row[f"main_peak_deg_phi{tag}"] = round(float(th[np.argmax(a)]), 2)
            if phi in exp:
                th_e, a_e = exp[phi]
                a_m = np.interp(th_e, th, a, period=360.0)
                row[f"corr_phi{tag}"] = round(pearson(a_m, a_e), 4)
                row[f"rms_diff_phi{tag}_pct"] = round(float(np.sqrt(np.mean((a_m - a_e) ** 2))), 3)
            else:
                row[f"corr_phi{tag}"] = round(pearson(a, curves[ref_v][phi][1]), 4)
                row[f"rms_diff_phi{tag}_pct"] = ""
        d0 = A[v][0.0]
        row.update({"rho_xx_mean_phi0": round(float(np.mean(d0["rho_xx"])), 6),
                    "dos_Ta_EF_mean": round(float(np.mean(d0["dos_Ta"])), 5),
                    "dos_Co_EF_mean": round(float(np.mean(d0["dos_Co"])), 5),
                    "n_Ta_per_site_mean": round(float(np.nanmean(d0["n_Ta"])), 6),
                    "n_Co_per_site_mean": round(float(np.nanmean(d0["n_Co"])), 6)})
        row["mu_Co"] = round(A[v]["mu_Co"], 6)
        if v in P and "mu_Co" in P[v]:
            row["mu_Co_ARPES"] = round(float(P[v]["mu_Co"]), 6)
            if abs(row["mu_Co_ARPES"] - row["mu_Co"]) > 5e-4:
                print(f"WARNING V={v:g}: mu_Co differs between AMR ({row['mu_Co']}) and ARPES ({row['mu_Co_ARPES']})",
                      flush=True)
        rows.append(row)

    def amr_panel(ax, v, phi, legend=False):
        if v in curves:
            th, a = curves[v][phi]
            ax.plot(th, a, color="navy", lw=1.6, label="model")
        if phi in exp:
            ax.plot(exp[phi][0], exp[phi][1], color="crimson", lw=1.4, ls="--", label="experiment")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_xlim(0, 360)
        ax.set_ylim(*ylim)
        ax.set_xticks(np.arange(0, 361, 90))
        ax.grid(alpha=0.3)
        if legend:
            ax.legend(fontsize=7, loc="upper right")

    # ---------------- decision sheet ----------------
    ncol = 6
    fig, axes = plt.subplots(len(vs), ncol, figsize=(3.3 * ncol, 2.9 * len(vs)), squeeze=False)
    col_titles = [r"$A(\mathbf{k}, E_F)$, $h=0$", r"$0^\circ$ cut", r"$60^\circ$ cut", r"$120^\circ$ cut",
                  r"AMR$_{xx}$, $\phi=0^\circ$", r"AMR$_{xx}$, $\phi=90^\circ$"]
    for r_i, v in enumerate(vs):
        row_axes = axes[r_i]
        tag = f"$V_{{\\mathrm{{CoTa}}}}$={v:g} eV\n({v / T1:.3f} $t_1$)" + ("\nreference" if v == ref_v else "")
        mu_v = A[v]["mu_Co"] if v in A else (float(P[v]["mu_Co"]) if v in P and "mu_Co" in P[v] else None)
        if J == 6 and mu_v is not None:
            tag += f"\n$\\mu_{{\\mathrm{{Co}}}}$={mu_v:.4f}"
        d = P.get(v)
        if d is not None:
            KX, KY = np.meshgrid(d["kx_vals"], d["ky_vals"])
            row_axes[0].pcolormesh(KX, KY, d["A_2D"], shading="auto", cmap="magma", rasterized=True)
            for dk in ("0", "60", "120"):
                row_axes[0].plot(d[f"k_path_x_{dk}"], d[f"k_path_y_{dk}"], color=CUT_COLORS[dk], ls="--", lw=0.9)
            row_axes[0].set_aspect("equal")
            vmax = max(float(np.max(d[f"A_{dk}"])) for dk in ("0", "60", "120"))
            K_DIST, E_GRID = np.meshgrid(d["k_dist"], d["E_vals"], indexing="ij")
            n_half = len(d["k_dist"]) // 2
            for c, dk in enumerate(("0", "60", "120"), start=1):
                ax = row_axes[c]
                ax.pcolormesh(K_DIST, E_GRID, d[f"A_{dk}"], shading="auto", cmap="magma", vmin=0, vmax=vmax,
                              rasterized=True)
                ax.axhline(0.0, color="cyan", ls="--", lw=0.7)
                ax.axvline(d["k_dist"][n_half], color="white", ls=":", lw=0.7)
                ax.set_xticks([d["k_dist"][0], d["k_dist"][n_half], d["k_dist"][-1]])
                ax.set_xticklabels([r"$K$", r"$M$", r"$K'$"])
                for sp in ax.spines.values():
                    sp.set_edgecolor(CUT_COLORS[dk])
                    sp.set_linewidth(1.5)
        else:
            for c in range(4):
                row_axes[c].text(0.5, 0.5, "no ARPES", ha="center", va="center", transform=row_axes[c].transAxes)
        amr_panel(row_axes[4], v, 0.0, legend=(r_i == 0))
        amr_panel(row_axes[5], v, 90.0)
        r = next((x for x in rows if x["V_CoTa"] == v), None)
        if r is not None:
            for c, tg in ((4, 0), (5, 90)):
                row_axes[c].text(0.02, 0.95, f"ptp {r[f'ptp_amr_phi{tg}_pct']:.0f}%  r={r[f'corr_phi{tg}']:.2f}",
                                 transform=row_axes[c].transAxes, fontsize=7, va="top")
        row_axes[0].set_ylabel(tag, fontsize=9, fontweight="bold")
        if r_i == 0:
            for c in range(ncol):
                row_axes[c].set_title(col_titles[c], fontsize=10, fontweight="bold")
    for c in (4, 5):
        axes[-1, c].set_xlabel(frame_lbl, fontsize=8)
    ref_txt = "r = correlation with experiment" if exp else f"r = correlation with V_CoTa={ref_v:g}"
    what = "V_CoTa scan" if J == 5 else "V_CoTa scan at fixed dressed Co level (mu_Co re-tuned)"
    fig.suptitle(f"Job {J}: {what} (t_perp = {T_PERP:g} eV) -- ARPES at E_F vs. zfAMR ({ref_txt})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(plot_dir / f"Job{J}_decision_sheet.pdf", dpi=150)
    plt.close(fig)

    if P:
        plot_arpes_vs_v(P, A, J, ref_v, plot_dir)

    if A:
        # ---------------- AMR vs V ----------------
        cmap = plt.get_cmap("viridis")
        vmax_v = max(A) if max(A) > 0 else 1.0
        fig, axes2 = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
        for ax, phi in zip(axes2, (0.0, 90.0)):
            for v in sorted(A):
                th, a = curves[v][phi]
                ax.plot(th, a, color=cmap(v / vmax_v), lw=2.4 if v == ref_v else 1.3,
                        label=f"V={v:g} ({v / T1:.3f} t1)")
            if phi in exp:
                ax.plot(exp[phi][0], exp[phi][1], color="crimson", lw=2.6, ls="--", label="experiment")
            ax.axhline(0, color="gray", lw=0.6)
            ax.set_xlim(0, 360)
            ax.set_xticks(np.arange(0, 361, 45))
            ax.set_xlabel(frame_lbl)
            ax.set_title(f"$\\phi = {int(phi)}^\\circ$", fontweight="bold")
            ax.grid(alpha=0.3)
        axes2[0].set_ylabel(r"AMR$_{xx}$ (%)")
        axes2[1].legend(fontsize=8, ncol=2, loc="upper right")
        fig.suptitle(f"Job {J}: zfAMR vs. V_CoTa (t_perp = {T_PERP:g} eV, h0 = 40 T, chi = 100)", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(plot_dir / f"Job{J}_AMR_vs_V.pdf", dpi=300)
        plt.close(fig)

        # ---------------- metrics vs V ----------------
        v_arr = np.array([r["V_CoTa"] for r in rows])
        fig, ax3 = plt.subplots(2, 3, figsize=(17, 9.5))
        for phi, col in ((0, "forestgreen"), (90, "firebrick")):
            ax3[0, 0].plot(v_arr, [r[f"ptp_amr_phi{phi}_pct"] for r in rows], "o-", color=col, label=f"$\\phi={phi}^\\circ$")
            ax3[0, 1].plot(v_arr, [r[f"main_peak_deg_phi{phi}"] for r in rows], "o-", color=col)
            ax3[0, 2].plot(v_arr, [r[f"corr_phi{phi}"] for r in rows], "o-", color=col)
        ax3[0, 0].set_ylabel("AMR$_{xx}$ peak-to-peak (%)")
        ax3[0, 0].set_title("1. AMR amplitude", fontweight="bold")
        ax3[0, 0].legend()
        ax3[0, 1].set_ylabel("main-peak angle (deg, plotted frame)")
        ax3[0, 1].set_title("2. Main-peak position", fontweight="bold")
        ax3[0, 2].set_ylabel("Pearson r")
        ax3[0, 2].set_title("3. Shape: " + ("vs experiment" if exp else f"vs V={ref_v:g}"), fontweight="bold")
        ax3[1, 0].plot(v_arr, [r["rho_xx_mean_phi0"] for r in rows], "o-", color="navy")
        ax3[1, 0].set_ylabel(r"$\langle\rho_{xx}\rangle_\theta$ ($\phi=0$)")
        ax3[1, 0].set_title("4. Mean resistivity", fontweight="bold")
        ax3[1, 1].plot(v_arr, [r["dos_Ta_EF_mean"] for r in rows], "o-", color="darkorange", label=r"DOS$_{\mathrm{Ta}}$")
        ax3[1, 1].plot(v_arr, [r["dos_Co_EF_mean"] for r in rows], "s--", color="purple", label=r"DOS$_{\mathrm{Co}}$")
        ax3[1, 1].set_title("5. DOS at $E_F$", fontweight="bold")
        ax3[1, 1].legend()
        ax3[1, 2].plot(v_arr, [r["n_Ta_per_site_mean"] for r in rows], "o-", color="teal", label=r"$n_{\mathrm{Ta}}$")
        ax3[1, 2].plot(v_arr, [r["n_Co_per_site_mean"] for r in rows], "s--", color="saddlebrown", label=r"$n_{\mathrm{Co}}$")
        ax3[1, 2].set_title("6. Band filling (electrons / site)", fontweight="bold")
        ax3[1, 2].legend()
        for ax in ax3.flatten():
            ax.set_xlabel(r"$V_{\mathrm{CoTa}}$ (eV)")
            if ref_v is not None:
                ax.axvline(ref_v, color="black", ls=":", lw=1)
            ax.grid(alpha=0.3)
        fig.suptitle(f"Job {J} metrics vs. V_CoTa (dotted: reference value)", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(plot_dir / f"Job{J}_metrics_vs_V.pdf", dpi=300)
        plt.close(fig)

        with open(plot_dir / f"job{J}_Vscan_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
    print(f"Saved Job {J} plots to {plot_dir}", flush=True)


if __name__ == "__main__":
    main()
