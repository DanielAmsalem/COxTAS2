# -*- coding: utf-8 -*-
"""
Job 8 plotter: the construction ladder (Co layer -> + Ta A -> + Ta B -> + t_perp or + V_CoTa) at h = 40 T,
chi = 100, against the full model (Job 6 at the same point).

Reads  <ROOT>/Job8_<variant>_*_h40.0_chi100/results_Job8_<variant>_h40.0_chi100_phi<phi>.json (investigation8_construction_AMR.py)
       <FULL_ROOT>/Job6_dressed_*_h40.0_chi100/results_Job6_dressed_h40.0_chi100_phi<phi>.json   (investigation6_dressedCo_AMR.py)
Writes <ROOT>/plots/
  Job8_ladder.pdf      AMR_xx(theta) for C1 (Co only), C2a (Ta A without J_CoTa), C2 (Ta A), C2B (Ta B), C3 (A + B)
                       and the full model; phi = 0 and 90 deg; detected peaks marked
  Job8_channels.pdf    V_CoTa = 0 channel decomposition. The Hamiltonian is then block diagonal, so
                       sigma(C3) = sigma_Co + sigma_TaA + sigma_TaB with sigma_Co = sigma(C1),
                       sigma_TaA = sigma(C2) - sigma(C1), sigma_TaB = sigma(C2B) - sigma(C1).
                       Shows each channel's own AMR, its share of <sigma_xx>, and C3 rebuilt from the channels.
  Job8_tperp_scan.pdf  C3 -> t_perp = 0.016 ... 0.065 (V = 0): curves, and peak-to-peak / main peak / correlation with
                       the full model and with C3 vs t_perp
  Job8_V_scan.pdf      C3 -> V_CoTa = 0.0175 ... 0.07 (t_perp = 0, dressed Co level fixed): the same
  Job8_JCo.pdf         Co layer alone at J_Co = 0.014, 0.028, 0.056: curves, peak positions and heights, harmonics
  job8_summary.csv     per (variant, phi): peak-to-peak, maxima (positions, heights), harmonics A2..A8, correlation
                       with the full model, <rho_xx>, <sigma_xx>, Co filling

Angles are in the experimental frame theta_exp = theta_sim + offset (default -90). Peaks: local maxima with
prominence >= max(3 % of the peak-to-peak, 0.1 percentage points). Missing variants are skipped.
The CSV also gives the peaks of the Hall-free rho_xx (antisymmetric sigma_xy removed): the T = 0 Fermi-sea Hall term
jumps at level crossings of the finite cluster and can add small spurious maxima where the AMR is small (Co layer).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)  # canonical_params.py lives in the repository root
from canonical_params import TAG, T_PERP, V_COTA, MU_CO_DRESSED

BASE = "/home/amsalda/Co3rd_Ta_S2"
PHIS = [0, 15, 30, 45, 60, 75, 90]
PROM_REL, PROM_ABS = 0.03, 0.1
LADDER = [("C1_Co", "C1: Co layer only"), ("C2a_TaA_noJCoTa", "C2a: + Ta A, J_CoTa = 0"),
          ("C2_TaA", "C2: + Ta A (with J_CoTa)"), ("C2B_TaB", "C2B: Co + Ta B only"),
          ("C3_TaAB", "C3: + Ta A + Ta B, t_perp = V = 0"), ("FULL", "full model (Job 6)")]
TPERPS = [round(f * T_PERP, 6) for f in (0.25, 0.5, 0.75, 1.0)]
VS = [round(f * V_COTA, 6) for f in (0.25, 0.5, 0.75, 1.0)]


def amr(r):
    r = np.asarray(r, dtype=float)
    return 100.0 * (r - r.mean()) / r.mean()


def periodic_peaks(th, a):
    if np.ptp(a) < 1e-9:
        return []
    n = len(a)
    idx, _ = find_peaks(np.concatenate([a, a, a]), prominence=max(PROM_REL * np.ptp(a), PROM_ABS))
    return sorted((float(th[i - n]), float(a[i - n])) for i in idx if n <= i < 2 * n)


def harmonics(a, orders=(2, 4, 6, 8)):
    f = np.fft.rfft(a) / len(a) * 2.0
    return {m: (float(abs(f[m])), float(np.degrees(np.angle(f[m])))) if m < len(f) else (float("nan"), float("nan"))
            for m in orders}


def pearson(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def corr_curves(c1, c2):
    """Shape correlation of two (theta, AMR) curves; c2 is interpolated periodically onto c1's angles."""
    if c1 is None or c2 is None:
        return float("nan")
    x = np.concatenate([c2[0] - 360.0, c2[0], c2[0] + 360.0])
    y = np.concatenate([c2[1], c2[1], c2[1]])
    return pearson(c1[1], np.interp(c1[0], x, y))


def load_variant(root, prefix):
    """{phi: dict(theta_sim, rho, sigma (N,2,2) in the current frame, n_Co)} or {} if missing."""
    out = {}
    for phi in PHIS:
        files = sorted(Path(root).glob(f"{prefix}_*_h40.0_chi100/results_{prefix}_h40.0_chi100_phi{phi}.json"))
        if not files:
            continue
        with open(files[0]) as f:
            res = sorted(json.load(f)["results"], key=lambda r: r["theta_deg"])
        sig = np.array([[[r["sigma_xx"], r["sigma_xy"]], [r["sigma_yx"], r["sigma_yy"]]] for r in res])
        out[phi] = {"th": np.array([r["theta_deg"] for r in res]), "rho": np.array([r["rho_xx"] for r in res]),
                    "sigma": sig, "n_Co": np.array([r.get("n_Co_per_site", np.nan) for r in res], dtype=float)}
    return out


def rho_from_sigma(sig):
    return np.array([np.linalg.inv(s)[0, 0] for s in sig])


def frame(th_sim, a, off):
    th = (th_sim + off) % 360.0
    o = np.argsort(th)
    return th[o], a[o]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=f"{BASE}/investigations/old_investigations_named_jobs/job8_construction_results_{TAG}")
    ap.add_argument("--full-root", default=f"{BASE}/investigations/old_investigations_named_jobs/job6_dressedCo_AMR_results_{TAG}_muCo{abs(MU_CO_DRESSED):g}")
    ap.add_argument("--theta-offset", type=float, default=-90.0)
    args = ap.parse_args()
    root = Path(args.root)
    plot_dir = root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    off = args.theta_offset

    names = [n for n, _ in LADDER if n != "FULL"] + [f"C4_tperp{t:g}" for t in TPERPS] + \
            [f"C5_V{v:g}" for v in VS] + ["C1_Co_JCo0.014", "C1_Co_JCo0.056"]
    D = {n: load_variant(root, f"Job8_{n}") for n in names}
    D["FULL"] = load_variant(args.full_root, "Job6_dressed")
    for n, d in D.items():
        if not d:
            print(f"[skip] {n}: no results found", flush=True)

    def curve(n, phi):
        d = D.get(n, {}).get(phi)
        if d is None:
            return None
        return frame(d["th"], amr(d["rho"]), off)

    # ---------------- summary
    rows = []
    for n, d in D.items():
        for phi, v in sorted(d.items()):
            th, a = frame(v["th"], amr(v["rho"]), off)
            pk = periodic_peaks(th, a)
            hm = harmonics(a)
            full = curve("FULL", phi)
            rows.append({
                "variant": n, "phi_deg": phi, "ptp_pct": round(float(np.ptp(a)), 3), "n_maxima": len(pk),
                "peak_positions_exp_deg": " ".join(f"{t:.0f}" for t, _ in pk),
                "n_maxima_hall_free": len(periodic_peaks(*frame(v["th"], amr(rho_from_sigma(
                    0.5 * (v["sigma"] + v["sigma"].transpose(0, 2, 1)))), off))),
                "peak_heights_pct": " ".join(f"{h:.1f}" for _, h in pk),
                **{f"A{m}_pct": round(hm[m][0], 3) for m in hm},
                **{f"phase{m}_deg": round(hm[m][1], 1) for m in hm},
                "corr_with_full": round(corr_curves((th, a), full), 4) if full is not None else "",
                "rho_mean": round(float(v["rho"].mean()), 6),
                "sigma_xx_mean": round(float(v["sigma"][:, 0, 0].mean()), 4),
                "n_Co_per_site": round(float(np.nanmean(v["n_Co"])), 4) if np.any(np.isfinite(v["n_Co"])) else "",
            })
    if rows:
        with open(plot_dir / "job8_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    def panel(ax, n, phi, label=None, color=None, peaks=True, **kw):
        c = curve(n, phi)
        if c is None:
            return None
        ax.plot(c[0], c[1], label=label, color=color, **kw)
        if peaks:
            for t, h in periodic_peaks(*c):
                ax.plot(t, h, "v", color=color or "k", ms=5)
        return c

    def style(ax, title):
        ax.axhline(0, color="#999999", lw=0.5)
        ax.set_xlim(0, 360)
        ax.set_xticks(range(0, 361, 90))
        ax.grid(alpha=0.25)
        ax.set_title(title, fontsize=9)

    # ---------------- ladder
    lad = [(n, lab) for n, lab in LADDER if D.get(n)]
    if lad:
        fig, axes = plt.subplots(len(lad), 2, figsize=(11, 2.6 * len(lad)), squeeze=False)
        for i, (n, lab) in enumerate(lad):
            for j, phi in enumerate((0, 90)):
                c = panel(axes[i, j], n, phi, color="#1f4e9c", lw=1.6)
                txt = f"{lab}, phi = {phi}"
                if c is not None:
                    txt += f": p-t-p {np.ptp(c[1]):.1f} %, {len(periodic_peaks(*c))} maxima"
                style(axes[i, j], txt)
                axes[i, j].set_ylabel("AMR (%)")
        for ax in axes[-1]:
            ax.set_xlabel("theta_exp (deg)")
        fig.suptitle("Job 8: construction ladder, h = 40 T, chi = 100", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        plt.savefig(plot_dir / "Job8_ladder.pdf", dpi=200)
        plt.close(fig)

    # ---------------- channels (V = 0)
    if all(D.get(n) for n in ("C1_Co", "C2_TaA", "C2B_TaB", "C3_TaAB")):
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        for j, phi in enumerate((0, 90)):
            s1 = D["C1_Co"][phi]["sigma"]
            ch = {"Co (C1)": s1, "Ta A (C2 - C1)": D["C2_TaA"][phi]["sigma"] - s1,
                  "Ta B (C2B - C1)": D["C2B_TaB"][phi]["sigma"] - s1}
            th_sim = D["C1_Co"][phi]["th"]
            tot = sum(ch.values())
            sxx_tot = tot[:, 0, 0].mean()
            ax = axes[j, 0]
            for (lab, s), col in zip(ch.items(), ("#1f4e9c", "#e07b00", "#2a9d5c")):
                th, a = frame(th_sim, amr(rho_from_sigma(s)), off)
                ax.plot(th, a, color=col, lw=1.6, label=f"{lab}: {100 * s[:, 0, 0].mean() / sxx_tot:.0f} % of sigma_xx")
            style(ax, f"channel AMR (each from its own sigma), phi = {phi}")
            ax.legend(fontsize=7)
            ax = axes[j, 1]
            th, a_sum = frame(th_sim, amr(rho_from_sigma(tot)), off)
            th3, a3 = frame(D["C3_TaAB"][phi]["th"], amr(D["C3_TaAB"][phi]["rho"]), off)
            ax.plot(th3, a3, color="#1f4e9c", lw=2.2, label="C3 computed")
            ax.plot(th, a_sum, "--", color="#e07b00", lw=1.4, label="Co + Ta A + Ta B channels")
            style(ax, f"additivity check, phi = {phi}: max |diff| = {np.max(np.abs(a3 - a_sum)):.2e} %")
            ax.legend(fontsize=7)
            ax = axes[j, 2]
            for (lab, s), col in zip(ch.items(), ("#1f4e9c", "#e07b00", "#2a9d5c")):
                th, ds = frame(th_sim, 100 * (s[:, 0, 0] - s[:, 0, 0].mean()) / sxx_tot, off)
                ax.plot(th, ds, color=col, lw=1.6, label=lab)
            style(ax, f"sigma_xx(theta) - <sigma_xx> per channel (% of total), phi = {phi}")
            ax.legend(fontsize=7)
        fig.suptitle("Job 8: V_CoTa = 0 channel decomposition (C3 = Co + Ta A + Ta B, exactly)", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(plot_dir / "Job8_channels.pdf", dpi=200)
        plt.close(fig)

    # ---------------- scans
    def scan_figure(tag, steps, key, xlabel, fname, title):
        seq = [("C3_TaAB", 0.0)] + [(f"{key}{s:g}", s) for s in steps]
        seq = [(n, s) for n, s in seq if D.get(n)]
        if not seq:
            return
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
        cmap = plt.get_cmap("viridis")
        for j, phi in enumerate((0, 90)):
            ax = axes[0, j]
            for k, (n, s) in enumerate(seq):
                panel(ax, n, phi, label=f"{tag} = {s:g}", color=cmap(k / max(1, len(seq) - 1)), peaks=False, lw=1.4)
            panel(ax, "FULL", phi, label="full model", color="#d62728", peaks=False, lw=2.0, ls="--")
            style(ax, f"phi = {phi}")
            ax.legend(fontsize=7)
            ax.set_xlabel("theta_exp (deg)")
            ax.set_ylabel("AMR (%)")
        for j, phi in enumerate((0, 90)):
            ax = axes[1, j]
            xs, ptp, cf, c3, pk = [], [], [], [], []
            c3c, fc = curve("C3_TaAB", phi), curve("FULL", phi)
            for n, s in seq:
                c = curve(n, phi)
                if c is None:
                    continue
                xs.append(s)
                ptp.append(np.ptp(c[1]))
                cf.append(corr_curves(c, fc))
                c3.append(corr_curves(c, c3c))
                pk.append(c[0][np.argmax(c[1])] % 180.0)
            ax.plot(xs, ptp, "o-", color="#1f4e9c", label="peak-to-peak (%)")
            ax2 = ax.twinx()
            ax2.plot(xs, cf, "s-", color="#d62728", label="corr with full model")
            ax2.plot(xs, c3, "^-", color="#2a9d5c", label="corr with C3")
            ax2.set_ylim(-1.05, 1.05)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("peak-to-peak (%)")
            ax2.set_ylabel("shape correlation")
            for x, p, y in zip(xs, pk, ptp):
                ax.annotate(f"{p:.0f}", (x, y), textcoords="offset points", xytext=(0, 6), fontsize=7, ha="center")
            ax.set_title(f"phi = {phi}: amplitude, shape (labels: main peak mod 180, exp frame)", fontsize=9)
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")
            ax.grid(alpha=0.25)
        fig.suptitle(title, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(plot_dir / fname, dpi=200)
        plt.close(fig)

    scan_figure("t_perp", TPERPS, "C4_tperp", "t_perp (eV)", "Job8_tperp_scan.pdf",
                "Job 8: from C3 (t_perp = V = 0) to t_perp = 0.065 eV with V_CoTa = 0")
    scan_figure("V_CoTa", VS, "C5_V", "V_CoTa (eV)", "Job8_V_scan.pdf",
                "Job 8: from C3 to V_CoTa = 0.07 eV with t_perp = 0 (dressed Co level fixed)")

    # ---------------- J_Co (Co layer alone)
    jseq = [(n, j) for n, j in (("C1_Co_JCo0.014", 0.014), ("C1_Co", 0.028), ("C1_Co_JCo0.056", 0.056)) if D.get(n)]
    if jseq:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
        cols = ("#2a9d5c", "#1f4e9c", "#e07b00")
        for j, phi in enumerate((0, 90)):
            ax = axes[0, j]
            for (n, jc), col in zip(jseq, cols):
                panel(ax, n, phi, label=f"J_Co = {jc:g} eV", color=col, lw=1.6)
            style(ax, f"Co layer alone (C1), phi = {phi}")
            ax.legend(fontsize=7)
            ax = axes[1, j]
            for (n, jc), col in zip(jseq, cols):
                c = curve(n, phi)
                hm = harmonics(c[1])
                ax.plot([2, 4, 6, 8], [hm[m][0] for m in (2, 4, 6, 8)], "o-", color=col, label=f"J_Co = {jc:g}")
            ax.set_yscale("log")
            ax.set(xlabel="harmonic m (cos m theta)", ylabel="|A_m| (%)", title=f"harmonics, phi = {phi}")
            ax.legend(fontsize=7)
            ax.grid(alpha=0.25, which="both")
        fig.suptitle("Job 8: the Co layer alone vs J_Co (h = 40 T, chi = 100)", fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(plot_dir / "Job8_JCo.pdf", dpi=200)
        plt.close(fig)
    print(f"Saved Job 8 plots to {plot_dir}", flush=True)


if __name__ == "__main__":
    main()
