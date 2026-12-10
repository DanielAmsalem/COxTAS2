# -*- coding: utf-8 -*-
"""
Investigation 10 plotter: the canting series of the zfAMR.

Combines every phi = 0 JSON of the investigation 6 model that is available:
  investigation 10  <BASE>/investigation10_canting_series_results_<TAG>_muCo0.0957/Inv10_series_h<h>_*/
  investigation 7   <BASE>/investigations/old_investigations_named_jobs/job7_hscan_results_<TAG>_muCo0.0957/Job7_dressed_*/
  investigation 6   <BASE>/investigations/old_investigations_named_jobs/job6_dressedCo_AMR_results_<TAG>_muCo0.0957/Job6_dressed_*/   (chi = 1, 10, 100)
c = chi h g mu_B. AMR = Hall-free (rho - <rho>) / <rho> in % (the Fermi-sea sigma_xy^anti is not smooth in c).
Writes <investigation 10 root>/plots/
  Inv10_harmonics_vs_c.pdf     |A_2n|(c), n = 1..8, phi = 0 and 90, with a_2n c^n from the small-c fit
  Inv10_coefficients.pdf       a_2n (AMR) against the harmonics of the canted texture itself (S_z and S_i.S_j of the four
                               sublattices): how much of each order is geometry and how much the electrons
  Inv10_ripple_birth.pdf       maxima (theta_sim, size = height) vs c; number of maxima and the harmonic order needed
  investigation10_summary.csv  one row per (source, h, chi, phi)
  investigation10_coefficients.csv  a_2n, geometric g_2n, ratios
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from amr_tools import load_phi_json, rho_phi, amr, harmonics, maxima_half, truncation_order, to_exp
from canonical_params import TAG, MU_CO_DRESSED

BASE = "/home/amsalda/Co3rd_Ta_S2"
TES = 0.00011576
SFX = f"{TAG}_muCo{abs(MU_CO_DRESSED):g}"
MS = list(range(2, 17, 2))


def collect(roots):
    pts = []
    for src, root, pattern in roots:
        for folder in sorted(glob.glob(os.path.join(root, pattern))):
            d = load_phi_json(folder, 0)
            if d is None:
                continue
            md, th, arr = d
            h, chi = float(md["h_tesla"]), float(md["chi"])
            pts.append({"src": src, "h": h, "chi": chi, "c": chi * h * TES, "th": th, "arr": arr})
    pts.sort(key=lambda p: p["c"])
    return pts


def texture_harmonics(c, n_theta=720):
    """Harmonic amplitudes (per quantity) of the canted broken-3Q texture: S_z and S_i.S_j of the 4 sublattices."""
    S0 = np.array([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]]) / np.sqrt(3.0)
    th = np.linspace(0, 360, n_theta, endpoint=False); t = np.deg2rad(-th)   # theta_eff = -theta_sim
    hh = np.stack([np.cos(t), np.sin(t), 0 * t], axis=1)
    S = S0[None, :, :] + c * np.einsum("ti,si->ts", hh, S0)[:, :, None] * hh[:, None, :]
    S /= np.linalg.norm(S, axis=2, keepdims=True)
    qs = [S[:, i, 2] for i in range(4)] + [np.sum(S[:, i] * S[:, j], axis=1) for i in range(4) for j in range(i + 1, 4)]
    out = {m: 0.0 for m in MS}
    for q in qs:
        H = harmonics(th, q, MS[-1])
        for m in MS:
            out[m] = max(out[m], H[m][0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inv10-root", default=f"{BASE}/investigation10_canting_series_results_{SFX}")
    ap.add_argument("--inv7-root", default=f"{BASE}/investigations/old_investigations_named_jobs/job7_hscan_results_{SFX}")
    ap.add_argument("--inv6-root", default=f"{BASE}/investigations/old_investigations_named_jobs/job6_dressedCo_AMR_results_{SFX}")
    ap.add_argument("--c-fit", type=float, default=0.05, help="largest c used for the small-c coefficients")
    args = ap.parse_args()
    pts = collect([("inv10", args.inv10_root, "Inv10_*"), ("inv7", args.inv7_root, "Job7_*"), ("inv6", args.inv6_root, "Job6_*")])
    pts = [p for p in pts if p["c"] > 0]
    if not pts:
        print("No data found")
        return
    plot_dir = os.path.join(args.inv10_root, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    print(f"{len(pts)} (h, chi) points, c = {pts[0]['c']:.4f} ... {pts[-1]['c']:.3f}")

    rows = []
    for p in pts:
        for phi in (0, 90):
            y = amr(rho_phi(p["arr"], phi, hall=False))
            H = harmonics(p["th"], y, MS[-1])
            p[f"A{phi}"] = {m: H[m][0] for m in H}
            p[f"max{phi}"] = maxima_half(p["th"], y)
            p[f"trunc{phi}"] = truncation_order(p["th"], y)
            row = {"source": p["src"], "h_tesla": p["h"], "chi": p["chi"], "c_canting": round(p["c"], 5), "phi": phi,
                   "ptp_pct": round(np.ptp(y), 4), "n_maxima_per_180": len(p[f"max{phi}"]),
                   "maxima_sim": " ".join(f"{a:.0f}({v:+.1f})" for a, v in p[f"max{phi}"]),
                   "maxima_exp": " ".join(f"{to_exp(a):.0f}" for a, _ in p[f"max{phi}"]),
                   "truncation_order": p[f"trunc{phi}"]}
            row.update({f"A{m}": f"{p[f'A{phi}'].get(m, float('nan')):.4g}" for m in MS})
            rows.append(row)
    with open(os.path.join(plot_dir, "investigation10_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # small-c coefficients a_2n = A_2n / c^n (median over c < c_fit, above round-off)
    coef = {}
    for m in MS:
        n = m // 2
        vals = [p["A0"][m] / p["c"] ** n for p in pts if p["c"] < args.c_fit and m in p["A0"] and p["A0"][m] > 1e-8]
        coef[m] = float(np.median(vals)) if vals else float("nan")
    cref = 0.05
    geo = texture_harmonics(cref)
    geo_coef = {m: geo[m] / cref ** (m // 2) for m in MS}
    with open(os.path.join(plot_dir, "investigation10_coefficients.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["m", "n", "a_2n_AMR_pct", "a_2n_over_a_2", "ratio_a_2n_over_a_2n-2", "root_test_a_2n^(-1/n)",
                    "texture_g_2n", "texture_g_2n_over_g_2"])
        for m in MS:
            n = m // 2
            w.writerow([m, n, f"{coef[m]:.4g}", f"{coef[m] / coef[2]:.4g}",
                        f"{coef[m] / coef[m - 2]:.4g}" if m > 2 else "", f"{coef[m] ** (-1.0 / n):.4g}" if coef[m] > 0 else "",
                        f"{geo_coef[m]:.4g}", f"{geo_coef[m] / geo_coef[2]:.4g}"])

    # ---- harmonics vs c
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    cs = np.array([p["c"] for p in pts])
    cgrid = np.logspace(np.log10(cs.min()), np.log10(cs.max()), 100)
    for j, phi in enumerate((0, 90)):
        for k, m in enumerate(MS):
            a = np.array([p[f"A{phi}"].get(m, np.nan) for p in pts])
            ax[j].loglog(cs, a, "o-", color=f"C{k}", ms=3, lw=1, label=f"|A{m}|")
            if phi == 0 and np.isfinite(coef[m]):
                ax[j].loglog(cgrid, coef[m] * cgrid ** (m // 2), ":", color=f"C{k}", lw=0.8)
        ax[j].set_ylim(1e-6, 300); ax[j].set_xlabel("canting c = chi h g mu_B"); ax[j].set_ylabel("harmonic amplitude (%)")
        ax[j].set_title(f"phi = {phi}" + (" (dotted: a_2n c^n from c < %g)" % args.c_fit if phi == 0 else ""))
        ax[j].grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=7, ncol=2)
    fig.suptitle("Investigation 10: AMR harmonics vs canting (Hall-free)")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv10_harmonics_vs_c.pdf")); plt.close(fig)

    # ---- coefficients: electrons vs geometry
    fig, ax = plt.subplots(figsize=(7, 5))
    n = np.array([m // 2 for m in MS])
    ax.semilogy(n, [coef[m] / coef[2] for m in MS], "ko-", label="AMR: a_2n / a_2")
    ax.semilogy(n, [geo_coef[m] / geo_coef[2] for m in MS], "C2s--", label="canted texture: g_2n / g_2 (max over S_z, S_i.S_j)")
    ax.set_xlabel("order n (harmonic m = 2n)"); ax.set_ylabel("coefficient of c^n, relative to n = 1")
    ax.set_title("Where the high harmonics come from: geometry vs electrons"); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv10_coefficients.pdf")); plt.close(fig)

    # ---- ripple birth
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for phi, col in ((0, "C0"), (90, "C1")):
        for p in pts:
            for a, v in p[f"max{phi}"]:
                ax[0 if phi == 0 else 1].scatter(p["c"], a, s=8 + 3 * abs(v), color=col, alpha=0.4 if v < 0 else 0.9)
        ax[2].plot(cs, [len(p[f"max{phi}"]) for p in pts], "o-", color=col, label=f"maxima per 180 deg, phi = {phi}")
        ax[2].plot(cs, [p[f"trunc{phi}"] or np.nan for p in pts], "s--", color=col, label=f"harmonic order needed, phi = {phi}")
    for a, phi in zip(ax[:2], (0, 90)):
        a.set_xscale("log"); a.set_ylim(0, 180); a.set_yticks(range(0, 181, 15)); a.grid(alpha=0.3)
        a.set_xlabel("c"); a.set_ylabel("maximum at theta_sim (deg)"); a.set_title(f"phi = {phi} (faint: maxima below <rho>)")
    ax[2].set_xscale("log"); ax[2].set_xlabel("c"); ax[2].legend(fontsize=7); ax[2].grid(alpha=0.3)
    fig.suptitle("Investigation 10: birth of the ripples")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv10_ripple_birth.pdf")); plt.close(fig)
    print(f"Saved investigation 10 plots to {plot_dir}")
    print("a_2n:", {m: round(coef[m], 3) for m in MS})


if __name__ == "__main__":
    main()
