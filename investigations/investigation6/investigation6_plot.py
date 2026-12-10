# -*- coding: utf-8 -*-
"""
Job 6 plotter: the canonical model with the dressed-level mu_Co (-0.0957 eV) against the canonical
results (mu_Co = 2.545 t_Co = -0.1105 eV), for the zfAMR and the ARPES.

Reads
  Job 6 AMR    <AMR_ROOT>/Job6_dressed_*_h<h>_chi<chi>/results_Job6_dressed_*_phi<phi>.json   (investigation6_dressedCo_AMR.py)
  Job 1 AMR    <REF_AMR_ROOT>/Job1_full_*_h<h>_chi<chi>/results_Job1_full_*_phi<phi>.json     (canonical)
  Job 6 ARPES  <ARPES_ROOT>/Job6_dressed/ARPES_dressed_<snapshot>.npz                         (investigation6_dressedCo_ARPES.py)
  Job 2 ARPES  <REF_ARPES_ROOT>/Job2_full/ARPES_full_<snapshot>.npz                           (canonical)
Writes <AMR_ROOT>/plots/
  Job6_AMR_vs_canonical.pdf       rows = Job 1's six (h, chi) points, columns = phi 0 and 90 deg
  Job6_AMR_all_phi_h40_chi100.pdf the flagship point at all seven current directions
  Job6_ARPES_vs_canonical_<snapshot>.pdf  A(k, E_F), K_Co-corner zoom, Co-only map (Job 6), 0/60/120 deg cuts;
                                  one colour scale per column
  job6_summary.csv                per (h, chi, phi): peak-to-peak, main peak (experimental frame), shape
                                  correlation and RMS difference between the two, <rho_xx>, Job 6 Co filling;
                                  with experimental files also the correlation of each with experiment

Experimental overlay (optional; keep the experimental files outside the repository), as in investigation5_plot.py:
  python investigation6_plot.py --exp-phi0 deviceA.csv --exp-phi90 deviceB.csv [--theta-offset -90]
Model angles are drawn in the experimental frame theta_exp = theta_sim + offset (default -90).
Missing inputs are reported and skipped, so the plotter also runs on partial results.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)  # canonical_params.py lives in the repository root
from canonical_params import TAG, MU_CO_DRESSED

# Helpers kept local (same definitions as in investigation5_plot.py), so this plotter is self-contained.
K_CO = 4.0 * np.pi / (3.0 * np.sqrt(3.0))   # |K_Co|: corner of the sqrt3 x sqrt3 Co Brillouin zone (a = 1)


def amr(r):
    r = np.asarray(r, dtype=float)
    return 100.0 * (r - r.mean()) / r.mean()


def pearson(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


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

BASE = "/home/amsalda/Co3rd_Ta_S2"
H_CHI = [(h, c) for h in (11.0, 40.0) for c in (1, 10, 100)]
PHIS = [0, 15, 30, 45, 60, 75, 90]
C_REF, C_NEW, C_EXP = "#1f4e9c", "#e07b00", "#222222"
LAB_REF = r"canonical, $\mu_{Co}$ = 2.545 $t_{Co}$ (Job 1)"
LAB_NEW = rf"dressed, $\mu_{{Co}}$ = {MU_CO_DRESSED:g} eV (Job 6)"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sfx = f"{TAG}_muCo{abs(MU_CO_DRESSED):g}"
    ap.add_argument("--amr-root", default=f"{BASE}/investigations/old_investigations_named_jobs/job6_dressedCo_AMR_results_{sfx}")
    ap.add_argument("--arpes-root", default=f"{BASE}/investigations/old_investigations_named_jobs/job6_dressedCo_ARPES_results_{sfx}")
    ap.add_argument("--ref-amr-root", default=f"{BASE}/investigations/old_investigations_named_jobs/job1_ablation_spin_results_{TAG}")
    ap.add_argument("--ref-arpes-root", default=f"{BASE}/investigations/old_investigations_named_jobs/job2_ARPES_ablation_results_{TAG}")
    ap.add_argument("--snapshot", default="h0_ref", help="ARPES snapshot: h0_ref, h40_th0, h40_th42, h40_th130")
    ap.add_argument("--exp-phi0", default=None, help="experimental zfAMR for current along phi = 0")
    ap.add_argument("--exp-phi90", default=None, help="experimental zfAMR for current along phi = 90 deg")
    ap.add_argument("--theta-offset", type=float, default=-90.0, help="theta_exp = theta_sim + offset (deg)")
    return ap.parse_args()


def load_curve(root, prefix, h, chi, phi):
    """theta_sim (deg), rho_xx and (if recorded) n_Co per theta, or None if the file is missing."""
    pat = f"{prefix}_*_h{h}_chi{chi}/results_{prefix}_h{h}_chi{chi}_phi{phi}.json"
    files = sorted(Path(root).glob(pat))
    if not files:
        return None
    with open(files[0]) as f:
        res = sorted(json.load(f)["results"], key=lambda r: r["theta_deg"])
    th = np.array([r["theta_deg"] for r in res])
    rho = np.array([r["rho_xx"] for r in res])
    n_co = np.array([r.get("n_Co_per_site", np.nan) for r in res], dtype=float)
    return th, rho, n_co


def periodic_interp(th_src, y_src, th_dst):
    o = np.argsort(th_src)
    xs, ys = th_src[o], y_src[o]
    xs = np.concatenate([xs - 360.0, xs, xs + 360.0])
    ys = np.concatenate([ys, ys, ys])
    return np.interp(th_dst, xs, ys)


def main_peak_exp(th_sim, a, offset):
    return float(((th_sim[np.argmax(a)] + offset) % 360.0) % 180.0)


def main():
    args = parse_args()
    amr_root = Path(args.amr_root)
    plot_dir = amr_root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    off = args.theta_offset
    exp = {}
    for phi, path in ((0, args.exp_phi0), (90, args.exp_phi90)):
        if path:
            exp[phi] = load_exp(path)

    # ------------------------------------------------------------------ AMR
    curves = {}
    for h, c in H_CHI:
        for phi in PHIS:
            ref = load_curve(args.ref_amr_root, "Job1_full", h, c, phi)
            new = load_curve(amr_root, "Job6_dressed", h, c, phi)
            if ref is None or new is None:
                if phi in (0, 90):
                    print(f"[skip] h={h} chi={c} phi={phi}: "
                          f"{'Job 1' if ref is None else ''}{' and ' if ref is None and new is None else ''}"
                          f"{'Job 6' if new is None else ''} results missing", flush=True)
                continue
            curves[(h, c, phi)] = (ref, new)
    if not curves:
        print(f"No matching Job 1 / Job 6 AMR results under {args.ref_amr_root} and {amr_root}", flush=True)

    rows = []
    for (h, c, phi), (ref, new) in sorted(curves.items()):
        (th_r, rho_r, _), (th_n, rho_n, nco_n) = ref, new
        a_r, a_n = amr(rho_r), amr(rho_n)
        a_n_on_r = periodic_interp(th_n, a_n, th_r)
        row = {
            "h_tesla": h, "chi": c, "phi_deg": phi,
            "ptp_canonical_pct": round(float(np.ptp(a_r)), 3),
            "ptp_dressed_pct": round(float(np.ptp(a_n)), 3),
            "main_peak_exp_canonical_deg": main_peak_exp(th_r, a_r, off),
            "main_peak_exp_dressed_deg": main_peak_exp(th_n, a_n, off),
            "corr_dressed_vs_canonical": round(pearson(a_r, a_n_on_r), 4),
            "rms_diff_pct": round(float(np.sqrt(np.mean((a_r - a_n_on_r) ** 2))), 3),
            "rho_mean_canonical": round(float(rho_r.mean()), 6),
            "rho_mean_dressed": round(float(rho_n.mean()), 6),
            "n_Co_per_site_dressed": round(float(np.nanmean(nco_n)), 4) if np.any(np.isfinite(nco_n)) else "",
        }
        if phi in exp:
            th_e, a_e = exp[phi]
            for tag, th_m, a_m in (("canonical", th_r, a_r), ("dressed", th_n, a_n)):
                te, ae = model_in_exp_frame(th_m, a_m, off)
                m_on_e = periodic_interp(te, ae, th_e)
                row[f"corr_exp_{tag}"] = round(pearson(a_e, m_on_e), 4)
                row[f"rms_exp_{tag}_pct"] = round(float(np.sqrt(np.mean((a_e - m_on_e) ** 2))), 3)
        rows.append(row)

    def draw(ax, h, c, phi, title_extra=""):
        (th_r, rho_r, _), (th_n, rho_n, _) = curves[(h, c, phi)]
        a_r, a_n = amr(rho_r), amr(rho_n)
        ax.plot(*model_in_exp_frame(th_r, a_r, off), color=C_REF, lw=1.8, label=LAB_REF)
        ax.plot(*model_in_exp_frame(th_n, a_n, off), color=C_NEW, lw=1.8, label=LAB_NEW)
        if phi in exp:
            ax.plot(exp[phi][0], exp[phi][1], "o", ms=3, color=C_EXP, label="experiment")
        r = pearson(a_r, periodic_interp(th_n, a_n, th_r))
        ax.set_title(f"h={h:g} T, chi={c}, phi={phi} deg{title_extra}\n"
                     f"r = {r:.3f}; p-t-p {np.ptp(a_r):.0f} % -> {np.ptp(a_n):.0f} %", fontsize=9)
        ax.axhline(0, color="#999999", lw=0.5)
        ax.set_xlim(0, 360)
        ax.set_xticks(range(0, 361, 90))
        ax.grid(alpha=0.25)

    present = [(h, c) for h, c in H_CHI if (h, c, 0) in curves or (h, c, 90) in curves]
    if present:
        fig, axes = plt.subplots(len(present), 2, figsize=(11, 2.9 * len(present)), squeeze=False)
        for i, (h, c) in enumerate(present):
            for j, phi in enumerate((0, 90)):
                ax = axes[i, j]
                if (h, c, phi) in curves:
                    draw(ax, h, c, phi)
                else:
                    ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
                ax.set_ylabel("AMR$_{xx}$ (%)")
        for ax in axes[-1]:
            ax.set_xlabel(r"$\theta$ (experimental frame, $\theta_{sim}$ %+g deg)" % off)
        axes[0, 0].legend(fontsize=7, loc="best")
        fig.suptitle("Job 6: zfAMR with the dressed-level $\\mu_{Co}$ vs the canonical model", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        plt.savefig(plot_dir / "Job6_AMR_vs_canonical.pdf", dpi=200)
        plt.close(fig)

    flag = [phi for phi in PHIS if (40.0, 100, phi) in curves]
    if flag:
        fig, axes = plt.subplots(1, len(flag), figsize=(3.3 * len(flag), 3.2), squeeze=False)
        for j, phi in enumerate(flag):
            draw(axes[0, j], 40.0, 100, phi)
            axes[0, j].set_xlabel(r"$\theta_{exp}$ (deg)")
        axes[0, 0].set_ylabel("AMR$_{xx}$ (%)")
        axes[0, 0].legend(fontsize=6, loc="best")
        fig.suptitle("Job 6: flagship point h = 40 T, chi = 100, all current directions", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.savefig(plot_dir / "Job6_AMR_all_phi_h40_chi100.pdf", dpi=200)
        plt.close(fig)

    if rows:
        with open(plot_dir / "job6_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)

    # ------------------------------------------------------------------ ARPES
    snap = args.snapshot
    sources = [("canonical (Job 2 'full')", Path(args.ref_arpes_root) / "Job2_full" / f"ARPES_full_{snap}.npz"),
               (f"dressed (Job 6), mu_Co = {MU_CO_DRESSED:g} eV",
                Path(args.arpes_root) / "Job6_dressed" / f"ARPES_dressed_{snap}.npz")]
    data = []
    for lab, p in sources:
        if p.exists():
            data.append((lab, dict(np.load(p))))
        else:
            print(f"[skip] ARPES file missing: {p}", flush=True)
    if data:
        cuts = [k for k in ("0", "60", "120") if all(f"A_{k}" in d for _, d in data)]
        cols = ["A(k, E_F), ARPES weights", "zoom: one K_Co corner", "Co-only A_Co(k, E_F)"] + \
               [f"{k} deg cut K_Co-M_Co-K'_Co" for k in cuts]
        vmax2 = max(np.percentile(d["A_2D"], 99.7) for _, d in data)
        co_maps = [d["A_2D_Co"] for _, d in data if "A_2D_Co" in d]
        vmaxc = max(np.percentile(m, 99.7) for m in co_maps) if co_maps else None
        vmax1 = {k: max(np.percentile(d[f"A_{k}"], 99.8) for _, d in data) for k in cuts}
        hx = K_CO * np.cos(np.deg2rad(np.arange(30, 391, 60)))
        hy = K_CO * np.sin(np.deg2rad(np.arange(30, 391, 60)))
        fig, axes = plt.subplots(len(data), len(cols), figsize=(3.7 * len(cols), 3.6 * len(data)), squeeze=False)
        for i, (lab, d) in enumerate(data):
            ext = [float(d["kx_vals"][0]), float(d["kx_vals"][-1]), float(d["ky_vals"][0]), float(d["ky_vals"][-1])]
            for j, (img, vm, zoom) in enumerate(((d["A_2D"], vmax2, None), (d["A_2D"], vmax2, (0.6, 3.6, -0.3, 2.7)),
                                                 (d.get("A_2D_Co"), vmaxc, None))):
                ax = axes[i, j]
                if img is None:
                    ax.text(0.5, 0.5, "not stored\n(Job 2 has no Co-only map)", ha="center", va="center",
                            transform=ax.transAxes, fontsize=9)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    continue
                ax.imshow(img, origin="lower", extent=ext, cmap="magma", vmin=0, vmax=vm, interpolation="nearest")
                ax.plot(hx, hy, color="cyan", ls="--", lw=0.6)
                if zoom:
                    ax.set_xlim(zoom[0], zoom[1])
                    ax.set_ylim(zoom[2], zoom[3])
                ax.set_aspect("equal")
            for j, k in enumerate(cuts):
                ax = axes[i, 3 + j]
                K_DIST, E_GRID = np.meshgrid(d["k_dist"], d["E_vals"], indexing="ij")
                ax.pcolormesh(K_DIST, E_GRID, d[f"A_{k}"], shading="auto", cmap="magma", vmin=0, vmax=vmax1[k],
                              rasterized=True)
                ax.axhline(0.0, color="white", ls=":", lw=0.7)
                ax.set_ylim(-0.15, 0.2)
                n_half = len(d["k_dist"]) // 2
                ax.set_xticks([d["k_dist"][0], d["k_dist"][n_half], d["k_dist"][-1]])
                ax.set_xticklabels([r"$K_{Co}$", r"$M_{Co}$", r"$K'_{Co}$"])
            axes[i, 0].set_ylabel(lab, fontsize=9, fontweight="bold")
        for j, t in enumerate(cols):
            axes[0, j].set_title(t, fontsize=9, fontweight="bold")
        fig.suptitle(f"Job 6 vs canonical ARPES, snapshot {snap}; one colour scale per column", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(plot_dir / f"Job6_ARPES_vs_canonical_{snap}.pdf", dpi=150)
        plt.close(fig)

    print(f"Saved Job 6 plots to {plot_dir}", flush=True)


if __name__ == "__main__":
    main()
