# -*- coding: utf-8 -*-
"""
Job 7 plotter: how many zfAMR peaks, where, and how large, as a function of the preparation field h.

Reads  <ROOT>/Job7_dressed_*_h<h>_chi100/results_Job7_dressed_h<h>_chi100_phi<phi>.json   (investigation7_hscan_AMR.py)
Writes <ROOT>/plots/
  Job7_AMR_vs_h_phi0.pdf, Job7_AMR_vs_h_phi90.pdf  one panel per h: AMR_xx(theta) with the detected peaks
  Job7_peaks_vs_h.pdf      number of maxima (all and positive) vs h; peak positions vs h (marker size = height);
                           peak-to-peak vs h; harmonic amplitudes |A_2n| vs the canting c on log-log axes with
                           c^n guides (the cos(2n theta) harmonic should start at order c^n)
  Job7_peak_count_map.pdf  number of maxima vs (h, phi)
  job7_summary.csv         per (h, phi): c, peak-to-peak, number of maxima / positive maxima, peak positions and
                           heights (experimental frame), harmonic amplitudes A2, A4, A6, A8 and phases

A peak is a local maximum of the periodic AMR curve with prominence >= max(PROM_REL * peak-to-peak, PROM_ABS).
Angles are given in the experimental frame theta_exp = theta_sim + offset (default -90, as in plot_zfAMR.py).
Hall term: rho_xx = [sigma^-1]_xx includes the antisymmetric (topological Hall) sigma_xy. Its T = 0 Fermi-sea part
jumps when a level of the finite L = 30 cluster crosses E_F as theta varies, which can add small spurious maxima when
the AMR itself is small (seen for the Co layer alone at h = 2-11 T). The CSV therefore also gives the peaks of the
Hall-free rho_xx (antisymmetric part of sigma removed); --no-hall uses that rho_xx in the figures.
Optional: --exp-phi0 / --exp-phi90 (experimental files outside the repo, two columns: angle, resistance) are drawn
on the h = 11 T panels (the experimental preparation field).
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
from canonical_params import TAG, MU_CO_DRESSED

BASE = "/home/amsalda/Co3rd_Ta_S2"
PHIS = [0, 15, 30, 45, 60, 75, 90]
TES_TO_EV = 0.00011576
CHI = 100.0
PROM_REL, PROM_ABS = 0.03, 0.1   # peak prominence: 3 % of the peak-to-peak, at least 0.1 percentage points


def amr(r):
    r = np.asarray(r, dtype=float)
    return 100.0 * (r - r.mean()) / r.mean()


def load_exp(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.split("#")[0].strip()
            parts = line.replace(",", " ").replace(";", " ").split()
            try:
                rows.append((round(float(parts[0]) % 360.0, 6), float(parts[1])))
            except (ValueError, IndexError):
                continue
    arr = np.array(rows)
    th = np.unique(arr[:, 0])
    return th, amr(np.array([arr[arr[:, 0] == t, 1].mean() for t in th]))


def periodic_peaks(th, a):
    """Local maxima of a periodic, uniformly sampled curve: list of (theta, height)."""
    if np.ptp(a) < 1e-9:
        return []
    n = len(a)
    ext = np.concatenate([a, a, a])
    idx, _ = find_peaks(ext, prominence=max(PROM_REL * np.ptp(a), PROM_ABS))
    return sorted((float(th[i - n]), float(a[i - n])) for i in idx if n <= i < 2 * n)


def harmonics(a, orders=(2, 4, 6, 8)):
    """Amplitude and phase (deg) of cos(m theta) components of a uniformly sampled 360-deg curve."""
    f = np.fft.rfft(a) / len(a) * 2.0
    return {m: (float(abs(f[m])), float(np.degrees(np.angle(f[m])))) if m < len(f) else (float("nan"), float("nan"))
            for m in orders}


def load(root):
    data = {}
    for d in sorted(Path(root).glob("Job7_dressed_*_chi100")):
        for jp in sorted(d.glob("results_Job7_dressed_*_phi*.json")):
            with open(jp) as f:
                J = json.load(f)
            md = J["metadata"]
            res = sorted(J["results"], key=lambda r: r["theta_deg"])
            th = np.array([r["theta_deg"] for r in res])
            rho = np.array([r["rho_xx"] for r in res])
            rho_nh = np.array([np.linalg.inv(np.array([[r["sigma_xx"], 0.5 * (r["sigma_xy"] + r["sigma_yx"])],
                                                       [0.5 * (r["sigma_xy"] + r["sigma_yx"]), r["sigma_yy"]]]))[0, 0]
                               for r in res])
            data[(float(md["h_tesla"]), int(round(md["phi_deg"])))] = (th, rho, rho_nh)
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=f"{BASE}/investigations/old_investigations_named_jobs/job7_hscan_results_{TAG}_muCo{abs(MU_CO_DRESSED):g}")
    ap.add_argument("--theta-offset", type=float, default=-90.0)
    ap.add_argument("--exp-phi0", default=None)
    ap.add_argument("--exp-phi90", default=None)
    ap.add_argument("--no-hall", action="store_true", help="figures from the Hall-free rho_xx (see docstring)")
    args = ap.parse_args()
    root = Path(args.root)
    data = load(root)
    if not data:
        raise FileNotFoundError(f"No Job 7 results in {root}")
    plot_dir = root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    off = args.theta_offset
    exp = {phi: load_exp(p) for phi, p in ((0, args.exp_phi0), (90, args.exp_phi90)) if p}
    hs = sorted({h for h, _ in data})

    # --- analysis per (h, phi), in the experimental frame
    rows, an = [], {}
    for (h, phi), (th_sim, rho_h, rho_nh) in sorted(data.items()):
        th = (th_sim + off) % 360.0
        o = np.argsort(th)
        th = th[o]
        a_h, a_nh = amr(rho_h)[o], amr(rho_nh)[o]
        pk_h, pk_nh = periodic_peaks(th, a_h), periodic_peaks(th, a_nh)
        rho, a, pk = (rho_nh, a_nh, pk_nh) if args.no_hall else (rho_h, a_h, pk_h)
        hm = harmonics(a)
        an[(h, phi)] = (th, a, pk, hm)
        rows.append({
            "h_tesla": h, "c_canting": round(CHI * h * TES_TO_EV, 4), "phi_deg": phi,
            "ptp_pct": round(float(np.ptp(a)), 3),
            "n_maxima": len(pk), "n_positive_maxima": sum(1 for _, v in pk if v > 0),
            "peak_positions_exp_deg": " ".join(f"{t:.0f}" for t, _ in pk),
            "peak_heights_pct": " ".join(f"{v:.1f}" for _, v in pk),
            **{f"A{m}_pct": round(hm[m][0], 4) for m in hm},
            **{f"phase{m}_deg": round(hm[m][1], 1) for m in hm},
            "n_maxima_with_hall": len(pk_h), "n_maxima_hall_free": len(pk_nh),
            "peak_positions_hall_free_exp_deg": " ".join(f"{t:.0f}" for t, _ in pk_nh),
            "rho_mean": round(float(rho.mean()), 6),
        })
    with open(plot_dir / "job7_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # --- AMR curves per h
    for phi in (0, 90):
        present = [h for h in hs if (h, phi) in an]
        if not present:
            continue
        nc = 4
        nr = int(np.ceil(len(present) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.0 * nr), squeeze=False)
        for k, h in enumerate(present):
            ax = axes[k // nc, k % nc]
            th, a, pk, _ = an[(h, phi)]
            ax.plot(th, a, color="#1f4e9c", lw=1.6)
            for t, v in pk:
                ax.plot(t, v, "v", color="#e07b00", ms=6)
            if h == 11.0 and phi in exp:
                ax.plot(exp[phi][0], exp[phi][1], "o", ms=2.5, color="#222222", label="experiment")
                ax.legend(fontsize=7)
            ax.axhline(0, color="#999999", lw=0.5)
            ax.set_xlim(0, 360)
            ax.set_xticks(range(0, 361, 90))
            ax.grid(alpha=0.25)
            npos = sum(1 for _, v in pk if v > 0)
            ax.set_title(f"h = {h:g} T (c = {CHI * h * TES_TO_EV:.2f}): {len(pk)} maxima, {npos} positive", fontsize=9)
        for k in range(len(present), nr * nc):
            axes[k // nc, k % nc].axis("off")
        fig.suptitle(f"Job 7: zfAMR vs preparation field, phi = {phi} deg (theta_exp = theta_sim {off:+g})"
                     + (", Hall-free rho_xx" if args.no_hall else ""),
                     fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig(plot_dir / f"Job7_AMR_vs_h_phi{phi}.pdf", dpi=200)
        plt.close(fig)

    # --- peaks vs h
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    cols = {0: "#1f4e9c", 90: "#e07b00"}
    for phi in (0, 90):
        hh = [h for h in hs if (h, phi) in an]
        if not hh:
            continue
        axes[0, 0].plot(hh, [len(an[(h, phi)][2]) for h in hh], "o-", color=cols[phi], label=f"all maxima, phi={phi}")
        axes[0, 0].plot(hh, [sum(1 for _, v in an[(h, phi)][2] if v > 0) for h in hh], "s--", color=cols[phi],
                        mfc="white", label=f"positive maxima, phi={phi}")
        for h in hh:
            for t, v in an[(h, phi)][2]:
                axes[0, 1].scatter(h + (1.5 if phi == 90 else -1.5), t, s=6 + 3 * abs(v), color=cols[phi],
                                   alpha=0.8 if v > 0 else 0.35)
        axes[1, 0].plot(hh, [np.ptp(an[(h, phi)][1]) for h in hh], "o-", color=cols[phi], label=f"phi={phi}")
    axes[0, 0].set(xlabel="h (T)", ylabel="number of maxima in 360 deg", title="Peak count")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(xlabel="h (T)", ylabel="peak position, theta_exp (deg)", ylim=(0, 360),
                   title="Peak positions (marker size = height; faint = negative maximum)")
    axes[1, 0].set(xlabel="h (T)", ylabel="peak-to-peak (%)", title="AMR amplitude")
    axes[1, 0].legend(fontsize=8)
    for ax in axes.flat[:3]:
        ax.grid(alpha=0.25)
    ax = axes[1, 1]
    hh = [h for h in hs if h > 0 and (h, 0) in an]
    cc = np.array([CHI * h * TES_TO_EV for h in hh])
    marks = {2: "o", 4: "s", 6: "^", 8: "D"}
    for m, mk in marks.items():
        amp = np.array([an[(h, 0)][3][m][0] for h in hh])
        ok = amp > 0
        if ok.any():
            ax.loglog(cc[ok], amp[ok], mk + "-", label=f"|A{m}| (cos {m} theta), phi = 0")
            n = m // 2
            ax.loglog(cc[ok], amp[ok][0] * (cc[ok] / cc[ok][0]) ** n, ":", color="#888888")
    ax.set(xlabel="canting c = chi h g mu_B", ylabel="harmonic amplitude (%)",
           title="Harmonics vs c (dotted: c^n from the smallest c)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, which="both")
    fig.suptitle("Job 7: zfAMR peaks vs preparation field (chi = 100)", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plot_dir / "Job7_peaks_vs_h.pdf", dpi=200)
    plt.close(fig)

    # --- peak count map
    M = np.full((len(PHIS), len(hs)), np.nan)
    for i, phi in enumerate(PHIS):
        for j, h in enumerate(hs):
            if (h, phi) in an:
                M[i, j] = len(an[(h, phi)][2])
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * len(hs), 4.2))
    im = ax.imshow(M, origin="lower", aspect="auto", cmap="viridis")
    for i in range(len(PHIS)):
        for j in range(len(hs)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{int(M[i, j])}", ha="center", va="center", color="white", fontsize=8)
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([f"{h:g}" for h in hs])
    ax.set_yticks(range(len(PHIS)))
    ax.set_yticklabels(PHIS)
    ax.set(xlabel="h (T)", ylabel="phi (deg)", title="Job 7: number of zfAMR maxima in 360 deg")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(plot_dir / "Job7_peak_count_map.pdf", dpi=200)
    plt.close(fig)
    print(f"Saved Job 7 plots to {plot_dir}", flush=True)


if __name__ == "__main__":
    main()
