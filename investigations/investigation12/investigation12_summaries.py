# -*- coding: utf-8 -*-
"""
Investigation 12: Summary_DoubleVHS pages for the two one-parameter scans, compiled into one PDF.

  Part A: t_Co scan at the canonical J_Co = 0.028 eV, |t_Co|/t1 = 0.055, 0.060, 0.062, 0.070, 0.075
          (investigation 12, INV12_SET=Jcanon; mu_Co = 2.545 t_Co + kappa V^2, or held fixed with INV12_MU=fixed)
  Part B: J_Co scan at the canonical t_Co = -0.0434 eV, J_Co/|t_Co| = 0, 0.645 (canonical), 1, 2, 4, 7, 10, 15
          (investigation 11)

Part A also has a metrics page (splitting, where the gamma band sits at M, dip, filling vs t_Co) and writes
investigation12_tscan_metrics.csv next to the PDF. The PDF goes to the plots/ folder of the last --jcanon root that has
data (the wide scan when present).

Each part opens with an overview page (one narrow column per parameter value; rows 3Q 0 deg, 1Q 0 deg, 1Q 60 deg,
2Q (120 deg) 0 deg cuts, each panel on its own colour scale), then one Summary page per value in the layout of
___paper_results/Summary_DoubleVHS_3Q_1Q_2Q_*: the 3Q Fermi surface with the three K_co - M_co - K'_co cuts, and the
3 x 3 grid of cuts (rows 3Q, 1Q, 2Q (120 deg); columns 0, 60, 120 deg) with the double-vHs badges of investigation 11.

Cut panels are drawn narrow in k and tall in E, with the energy window zoomed to the Co bands of that value
(-0.10 ... +0.13 eV at the canonical parameters, growing with J_Co + |t_Co| up to -0.8 ... +1.0 eV; the extra 30 % above
keeps the badge off the upper branches), so the gap and the two vHs maxima stand out. The badges are computed on the Co-projected cuts within +/-0.3 eV, whatever the displayed window.

Part A merges every t_Co run at canonical J_Co it finds: the narrow scan (0.055 ... 0.075, folder suffix _Jcanon) and the
wide scan (0.04 ... 0.12, suffix _Jcanon_twide, INV12_T=wide); a value present in both is taken once.

Usage: python investigation12_summaries.py [--jcanon ROOT [ROOT ...]] [--inv11 ROOT] [--out FILE.pdf]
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
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "investigation11"))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))
from canonical_params import TAG, MU_CO_DRESSED
from investigation11_plot import double_vhs, rotate_cw, TEXTURES, CUTS, BADGE

BASE = "/home/amsalda/Co3rd_Ta_S2"
T1 = 0.7
T_CANON = 0.062
WINDOWS = (0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.00)
OVERVIEW_ROWS = [("3Q", "0"), ("1Q", "0"), ("1Q", "60"), ("2Q_120", "0")]
TEX_LABEL = dict(TEXTURES)
HEADROOM = 1.3   # displayed window: -W ... +1.3 W


def window_for(j_co, t_co):
    """Half-width of the displayed energy window: the smallest of WINDOWS above 1.15 (J_Co + |t_Co|)."""
    need = 1.15 * (abs(j_co) + abs(t_co))
    return next((w for w in WINDOWS if w >= need), WINDOWS[-1])


def load(root, prefix):
    """{value key: {texture: npz dict}} for one results folder."""
    out = {}
    for f in sorted(glob.glob(os.path.join(root, f"{prefix}_*", "ARPES_*.npz"))):
        d = np.load(f, allow_pickle=True)     # lazy: arrays are read when used
        key = os.path.basename(os.path.dirname(f))[len(prefix) + 1:]
        out.setdefault(key, {})[str(d["texture"])] = d
    return {k: v for k, v in out.items() if all(t in v for t, _ in TEXTURES)}


def tco_of(d):
    return float(d["t_Co"]) if "t_Co" in d.files else -T_CANON * T1


def badge(ax, res, fs=9):
    if res["status"] == "double":
        txt = "Double VHS" + (f"\ngap {res['gap_meV']:.0f} meV" if np.isfinite(res["gap_meV"]) else "")
    elif res["status"] == "single":
        txt = "Single VHS\n(No Split)"
    else:
        txt = "No $\\gamma$ vHs at M\n(within $\\pm$0.3 eV)"
    ax.text(0.5, 0.97, txt, transform=ax.transAxes, ha="center", va="top", fontsize=fs, fontweight="bold", color="white",
            linespacing=1.1, bbox=dict(boxstyle="round,pad=0.25", facecolor=BADGE[res["status"]], edgecolor="white", alpha=0.9))


def cut_panel(ax, d, ck, W, vmax=None, spine=None):
    E = d["E_vals"].astype(float)
    kd = d["k_dist"].astype(float)
    half = int(d["k_half_index"])
    win = (E >= -W - 1e-9) & (E <= HEADROOM * W + 1e-9)   # headroom above +W keeps the badge off the upper branches
    A = d[f"A_{ck}"][:, win]
    if vmax is None:
        vmax = float(np.percentile(A, 99.7)) or float(A.max())
    dk, dE = kd[1] - kd[0], E[1] - E[0]   # uniform grids: an image is lighter than a mesh in the PDF
    im = ax.imshow(A.T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=vmax, interpolation="nearest",
                   extent=(kd[0] - dk / 2, kd[-1] + dk / 2, E[win][0] - dE / 2, E[win][-1] + dE / 2))
    ax.axvline(kd[half], color="white", ls=":", lw=1.2, alpha=0.8)
    ax.axhline(0.0, color="white", ls="-", lw=0.5, alpha=0.35)
    ax.set_ylim(-W, min(HEADROOM * W, float(E[-1])))
    ax.set_xticks([kd[0], kd[half], kd[-1]])
    if spine:
        for s in ax.spines.values():
            s.set_edgecolor(spine); s.set_linewidth(2.4)
    return im


def value_text(d):
    t = abs(tco_of(d)) / T1
    j = float(d["J_Co"])
    jr = j / (t * T1)
    return (rf"$|t_{{Co}}|/t_1$ = {t:.3g}, $J_{{Co}}$ = {1e3 * j:.1f} meV ($J_{{Co}}/|t_{{Co}}|$ = {jr:.3g}), "
            rf"$\mu_{{Co}}$ = {float(d['mu_Co']):.4f} eV, $n_{{Co}}$(3Q) = {float(d['n_Co_per_site']):.2f}")


def summary_page(pdf, ds, part, label):
    d3 = ds["3Q"]
    t_co = tco_of(d3)
    W = window_for(float(d3["J_Co"]), t_co)
    half = int(d3["k_half_index"])
    kx, ky = d3["kx_vals"], d3["ky_vals"]
    K0 = np.array([float(d3["k_path_x_0"][0]), float(d3["k_path_y_0"][0])])
    hexagon = np.array([rotate_cw(K0, 60 * j) for j in range(7)])

    fig = plt.figure(figsize=(18, 11.8))
    gs = gridspec.GridSpec(3, 6, width_ratios=[3.0, 0.16, 0.85, 0.85, 0.85, 0.06], wspace=0.10, hspace=0.12,
                           left=0.04, right=0.96, top=0.88, bottom=0.06)
    ax = fig.add_subplot(gs[:, 0])
    im = ax.imshow(d3["A_2D"], origin="lower", cmap="magma", interpolation="nearest",
                   extent=(float(kx[0]), float(kx[-1]), float(ky[0]), float(ky[-1])))
    ax.plot(hexagon[:, 0], hexagon[:, 1], ":", color="white", lw=1.2, alpha=0.45)
    for ck, lab, col in CUTS:
        ax.plot(d3[f"k_path_x_{ck}"], d3[f"k_path_y_{ck}"], "--", color=col, lw=2.8, label=f"{lab} ($K - M - K'$)")
        ax.scatter(d3[f"k_path_x_{ck}"][half], d3[f"k_path_y_{ck}"][half], color=col, edgecolor="black", s=55, zorder=6)
    ax.set_aspect("equal"); ax.set_xlabel("$k_x$ ($1/a$)"); ax.set_ylabel("$k_y$ ($1/a$)")
    ax.set_title("2D ARPES Fermi Surface (3Q) & Superlattice $K - M - K'$ Cuts", fontsize=13, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.85, facecolor="#1a1a1a", labelcolor="white")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.06, orientation="horizontal")
    cb.set_label(r"2D Spectral Weight $A(\mathbf{k}, E_F)$")

    E = d3["E_vals"].astype(float)
    win = (E >= -W - 1e-9) & (E <= HEADROOM * W + 1e-9)
    vmax = max(float(np.percentile(ds[t][f"A_{ck}"][:, win], 99.8)) for t, _ in TEXTURES for ck, _, _ in CUTS)
    counts = {}
    for ri, (tex, tlab) in enumerate(TEXTURES):
        d = ds[tex]
        res = {ck: double_vhs(d[f"A_Co_{ck}"].astype(float), d["E_vals"].astype(float), int(d["k_half_index"])) for ck, _, _ in CUTS}
        counts[tex] = sum(r["status"] == "double" for r in res.values())
        for ci, (ck, clab, col) in enumerate(CUTS):
            a = fig.add_subplot(gs[ri, ci + 2])
            im1 = cut_panel(a, d, ck, W, vmax=vmax, spine=col)
            badge(a, res[ck])
            a.text(0.95, 0.03, tlab, transform=a.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold", color="white",
                   bbox=dict(boxstyle="round,pad=0.2", facecolor="#1a1a1a", edgecolor="white", alpha=0.85))
            if ri == 0:
                a.set_title(f"{clab}\n($K_{{co}} - M_{{co}} - K'_{{co}}$)", fontsize=11, fontweight="bold", pad=6)
            if ci == 0:
                a.set_ylabel("Energy (eV)", fontsize=11, fontweight="bold")
            else:
                a.set_yticklabels([])
            a.set_xticklabels([r"$K_{co}$", r"$M_{co}$", r"$K'_{co}$"] if ri == 2 else [])
    cax = fig.add_subplot(gs[:, 5]); cb1 = fig.colorbar(im1, cax=cax); cb1.set_label("1D Spectral Weight $A(k, E)$", fontweight="bold")
    fig.suptitle(f"{part}: {label}\n{value_text(d3)}   |   double VHS: 3Q {counts['3Q']}/3, 1Q {counts['1Q']}/3, "
                 f"2Q (120°) {counts['2Q_120']}/3   |   cuts shown from {-W:g} to +{HEADROOM * W:.3g} eV", fontsize=13, fontweight="bold", y=0.975)
    pdf.savefig(fig, dpi=200); plt.close(fig)


def overview_page(pdf, scan, part, labels):
    keys = list(scan)
    fig, axs = plt.subplots(len(OVERVIEW_ROWS), len(keys), figsize=(max(2.3 * len(keys) + 1.6, 9.0), 11.8), squeeze=False)
    for ci, key in enumerate(keys):
        ds = scan[key]
        t_co = tco_of(ds["3Q"])
        W = window_for(float(ds["3Q"]["J_Co"]), t_co)
        for ri, (tex, ck) in enumerate(OVERVIEW_ROWS):
            a = axs[ri, ci]
            d = ds[tex]
            cut_panel(a, d, ck, W, spine=dict((c, col) for c, _, col in CUTS)[ck])
            badge(a, double_vhs(d[f"A_Co_{ck}"].astype(float), d["E_vals"].astype(float), int(d["k_half_index"])), fs=7.5)
            a.tick_params(labelsize=8)
            a.set_xticklabels([r"$K$", r"$M$", r"$K'$"] if ri == len(OVERVIEW_ROWS) - 1 else [])
            if ri == 0:
                a.set_title(labels[key], fontsize=10)
            if ci == 0:
                a.set_ylabel(f"{TEX_LABEL[tex]}, {ck}° cut\nE (eV)", fontsize=10)
    fig.suptitle(f"{part}: overview of the 0° and 60° cuts\n(each panel on its own colour scale; the energy window grows with "
                 f"$J_{{Co}} + |t_{{Co}}|$, see the y ticks)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    pdf.savefig(fig, dpi=200); plt.close(fig)


SERIES = {"3Q": ("#257de0", "o"), "1Q": ("#f47230", "s"), "2Q_120": ("#00b894", "^")}


def tscan_metrics(tscan):
    """Per t_Co and texture: verdict, splitting, lower branch at M and K, dip, vHs position, filling (Co-projected 0 deg cut;
    1Q also on its 60 deg cut, which the stripe leaves gapless: the dome top there tracks the bare band)."""
    from investigation12_plot import brim_fraction
    rows = []
    for key, ds in tscan.items():
        for tex, ck in (("3Q", "0"), ("1Q", "0"), ("1Q", "60"), ("2Q_120", "0")):
            d = ds[tex]
            E = d["E_vals"].astype(float); kd = d["k_dist"].astype(float); half = int(d["k_half_index"])
            A = d[f"A_Co_{ck}"].astype(float)
            r = double_vhs(A, E, half)
            rows.append({"t_over_t1": round(abs(tco_of(d)) / T1, 4), "t_Co_meV": round(1e3 * tco_of(d), 1),
                         "J_Co_meV": round(1e3 * float(d["J_Co"]), 1), "J_over_tCo": round(float(d["J_over_tCo"]), 3),
                         "mu_Co_eV": round(float(d["mu_Co"]), 5), "texture": tex, "cut_deg": ck, "verdict": r["status"],
                         "splitting_meV": round(r["gap_meV"], 1), "E_M_meV": round(r["E_M_meV"], 1), "E_K_meV": round(r["E_K_meV"], 1),
                         "dip_meV": round(-r["P_in_meV"], 1),
                         "vHs_position_MK": round(brim_fraction(A, E, kd, half), 3) if r["status"] == "double" else float("nan"),
                         "Co_EDC_peaks_at_M_meV": r["M_peaks_meV"], "n_Co_per_site": round(float(d["n_Co_per_site"]), 4)})
    return rows


def metrics_page(pdf, rows, part):
    def series(tex, ck, field):
        rr = sorted((r for r in rows if r["texture"] == tex and r["cut_deg"] == ck), key=lambda r: r["t_over_t1"])
        return np.array([r["t_over_t1"] for r in rr]), np.array([r[field] for r in rr], dtype=float)
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    a = axs[0, 0]
    for tex, ck, lab in (("3Q", "0", "3Q"), ("1Q", "0", "1Q (0° cut)")):
        x, y = series(tex, ck, "splitting_meV"); col, mk = SERIES[tex]
        a.plot(x, y, marker=mk, color=col, lw=2, ms=8, label=lab)
    jm = rows[0]["J_Co_meV"]
    a.axhline(jm, color="#9e9e9e", ls="--", lw=1.2); a.text(a.get_xlim()[1], jm, " $J_{Co}$", va="center", color="#616161")
    a.axhline(2 * jm, color="#9e9e9e", ls="--", lw=1.2); a.text(a.get_xlim()[1], 2 * jm, " $2J_{Co}$", va="center", color="#616161")
    a.set_ylabel("splitting at $M_{co}$ (meV)"); a.set_title("Splitting at M (first order: 3Q $J_{Co}$, 1Q $2J_{Co}$)", fontsize=11)
    a.set_ylim(bottom=0)
    a = axs[0, 1]
    for tex, ck, lab, ls in (("3Q", "0", "3Q: lower branch at M", "-"), ("1Q", "0", "1Q 0°: lower branch at M", "-"),
                             ("1Q", "60", "1Q 60° (no gap): dome top at M", ":")):
        x, y = series(tex, ck, "E_M_meV"); col, mk = SERIES[tex]
        a.plot(x, y, marker=mk, color=col, lw=2, ms=8, ls=ls, label=lab)
    a.axhline(0, color="black", lw=0.8)
    a.set_ylabel("energy at $M_{co}$ relative to $E_F$ (meV)"); a.set_title("Where the γ band sits at M", fontsize=11)
    a = axs[1, 0]
    for tex, ck, lab in (("3Q", "0", "3Q"), ("1Q", "0", "1Q (0° cut)")):
        x, y = series(tex, ck, "vHs_position_MK"); col, mk = SERIES[tex]
        ok = np.isfinite(y)
        a.plot(x[ok], y[ok], marker=mk, color=col, lw=2, ms=8, label=lab)
    a.axhline(0.2, color="#9e9e9e", ls="--", lw=1.2)
    a.text(a.get_xlim()[0], 0.2, " one step of the L = 30 k-mesh", va="bottom", color="#616161", fontsize=9)
    a.set_ylim(0, 0.5)
    a.set_ylabel(r"$|k_\mathrm{max} - M|$ / $|K - M|$")
    a.set_title("Where the two vHs maxima sit (the dip at M is only 2-4 meV throughout)", fontsize=11)
    a = axs[1, 1]
    for tex in ("3Q", "1Q", "2Q_120"):
        x, y = series(tex, "0", "n_Co_per_site"); col, mk = SERIES[tex]
        a.plot(x, y, marker=mk, color=col, lw=2, ms=8, label=TEX_LABEL[tex])
    a.set_ylabel(r"$n_{Co}$ (electrons per Co)"); a.set_title("Co filling", fontsize=11)
    for a in axs.flat:
        a.grid(alpha=0.25); a.legend(frameon=False, fontsize=9)
        a.axvline(T_CANON, color="#bdbdbd", ls=":", lw=1)
        a.set_xlabel(r"$|t_{Co}|/t_1$  (canonical 0.062, dotted)")
    fig.suptitle(f"{part}: what $t_{{Co}}$ does at fixed $J_{{Co}}$ (Co-projected cuts; criterion of investigation 11)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    jroot = f"{BASE}/investigation12_tCo_Jco_scan_ARPES_results_{TAG}_mu{os.environ.get('INV12_MU', 'scaled')}_Jcanon"
    ap.add_argument("--jcanon", nargs="+", default=[jroot, jroot + "_twide"])
    ap.add_argument("--inv11", default=f"{BASE}/investigation11_Jco_scan_ARPES_results_{TAG}_muCo{abs(MU_CO_DRESSED):g}")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tscan = {}
    for root in args.jcanon:                       # narrow and wide t_Co scans at canonical J_Co, one entry per t_Co
        for key, ds in load(root, "Inv12").items():
            tscan.setdefault(round(abs(float(ds["3Q"]["t_Co"])), 5), ds)
    tscan = dict(sorted(tscan.items()))
    with_data = [r for r in args.jcanon if load(r, "Inv12")]
    # default: next to the newest t_Co results (the last root given that has data), e.g. ..._Jcanon_twide/plots/
    out = args.out or os.path.join((with_data or args.jcanon)[-1], "plots", "Inv12_Summary_DoubleVHS_tCo_and_Jco_scans.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    jscan = load(args.inv11, "Inv11")
    jscan = dict(sorted(jscan.items(), key=lambda kv: float(kv[1]["3Q"]["J_over_tCo"])))
    if not tscan and not jscan:
        print("No data found."); return

    with PdfPages(out) as pdf:
        partA = r"A. $t_{Co}$ scan at the canonical $J_{Co}$ = 28 meV"
        if tscan:
            labels = {k: rf"$|t_{{Co}}|/t_1$ = {abs(float(v['3Q']['t_Co'])) / T1:.3g}"
                         + ("\n(canonical)" if abs(abs(float(v['3Q']['t_Co'])) / T1 - T_CANON) < 5e-4 else
                            f"\n$J_{{Co}}/|t_{{Co}}|$ = {float(v['3Q']['J_over_tCo']):.2f}") for k, v in tscan.items()}
            overview_page(pdf, tscan, partA, labels)
            rows = tscan_metrics(tscan)
            metrics_page(pdf, rows, partA)
            with open(os.path.join(os.path.dirname(out), "investigation12_tscan_metrics.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            for k, ds in tscan.items():
                summary_page(pdf, ds, partA, labels[k].replace("\n", " "))
        partB = r"B. $J_{Co}$ scan at the canonical $t_{Co}$ = −43.4 meV"
        if jscan:
            labels = {k: rf"$J_{{Co}}/|t_{{Co}}|$ = {float(v['3Q']['J_over_tCo']):.3g}"
                         + ("\n(canonical)" if k == "Jco_canonical" else f"\n$J_{{Co}}$ = {1e3 * float(v['3Q']['J_Co']):.0f} meV")
                      for k, v in jscan.items()}
            overview_page(pdf, jscan, partB, labels)
            for k, ds in jscan.items():
                summary_page(pdf, ds, partB, labels[k].replace("\n", " "))
        d = pdf.infodict()
        d["Title"] = "Investigation 12: Summary_DoubleVHS pages, t_Co scan (canonical J_Co) and J_Co scan (canonical t_Co)"
    print(f"Saved {out}  (t_Co scan: {len(tscan)} values, J_Co scan: {len(jscan)} values)")


if __name__ == "__main__":
    main()
