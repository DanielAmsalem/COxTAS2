# -*- coding: utf-8 -*-
"""
Investigation 12: Summary_DoubleVHS pages for the two one-parameter scans, compiled into one PDF (for the ARPES team).

  Part A: t_Co scan at the canonical J_Co = 0.028 eV. Default |t_Co|/t1 = 0.04, 0.062 (canonical), 0.08, 0.12
          (--t-values); taken from every t_Co run at canonical J_Co found: the narrow scan (0.055 ... 0.075, folder
          suffix _Jcanon) and the wide scan (0.04 ... 0.12, suffix _Jcanon_twide, INV12_T=wide), one entry per value.
  Part B: J_Co scan of investigation 11 at the canonical t_Co = -0.0434 eV, J_Co/|t_Co| = 0, 0.645 (canonical), 1, 2,
          4, 7 (--j-max 7; investigation 11 also has 10 and 15).

Each part opens with an overview page (one narrow column per value; rows 3Q 0 deg, 1Q 0 deg, 1Q 60 deg, 2Q (120 deg)
0 deg cuts, each panel on its own colour scale), then one Summary page per value in the layout of
___paper_results/Summary_DoubleVHS_3Q_1Q_2Q_*: the 3Q Fermi surface with the three K_co - M_co - K'_co cuts, and the
3 x 3 grid of cuts (rows 3Q, 1Q, 2Q (120 deg); columns 0, 60, 120 deg), each with its Double / Single VHS badge
(criterion of investigation 11, on the Co-projected cuts within +/-0.3 eV).

Cut panels are narrow in k and tall in E: every cut is shown from -W to +0.05 eV (the lower gamma branch; the upper
split-off levels are left out), with W = 0.08 eV at the canonical point, growing with J_Co + |t_Co| up to 0.4 eV at
J_Co = 7 |t_Co|. The PDF has sidebar bookmarks (A / B, overview, one entry per value) when pypdf is installed.
--metrics adds a page of t_Co metrics and investigation12_tscan_metrics.csv. The PDF goes to the plots/ folder of the
last --jcanon root that has data (the wide scan when present).

Usage: python investigation12_summaries.py [--jcanon ROOT [ROOT ...]] [--inv11 ROOT] [--t-values ...] [--j-max J]
                                            [--metrics] [--out FILE.pdf]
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
WINDOWS = (0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80)
TOP_E = 0.05            # every cut is shown up to +0.05 eV: the lower gamma branch, not the upper split-off levels
OVERVIEW_ROWS = [("3Q", "0"), ("1Q", "0"), ("1Q", "60"), ("2Q_120", "0")]
TEX_LABEL = dict(TEXTURES)


def window_for(j_co, t_co):
    """Depth of the displayed energy window (shown from -W to +TOP_E): the smallest of WINDOWS above J_Co + |t_Co|."""
    need = abs(j_co) + abs(t_co)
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


BADGE_TEXT = {"double": "Double VHS", "single": "Single VHS (No Split)", "none": "No clear vHs at M"}


def badge(ax, res, fs=9.5):
    """The verdict only, at the bottom of the panel (below the bands near E_F)."""
    ax.text(0.5, 0.03, BADGE_TEXT[res["status"]], transform=ax.transAxes, ha="center", va="bottom", fontsize=fs,
            fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BADGE[res["status"]], edgecolor="white", alpha=0.9))


def cut_panel(ax, d, ck, W, vmax=None, spine=None):
    E = d["E_vals"].astype(float)
    kd = d["k_dist"].astype(float)
    half = int(d["k_half_index"])
    win = (E >= -W - 1e-9) & (E <= TOP_E + 1e-9)
    A = d[f"A_{ck}"][:, win]
    if vmax is None:
        vmax = float(np.percentile(A, 99.7)) or float(A.max())
    dk, dE = kd[1] - kd[0], E[1] - E[0]   # uniform grids: an image is lighter than a mesh in the PDF
    im = ax.imshow(A.T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=vmax, interpolation="nearest",
                   extent=(kd[0] - dk / 2, kd[-1] + dk / 2, E[win][0] - dE / 2, E[win][-1] + dE / 2))
    ax.axvline(kd[half], color="white", ls=":", lw=1.2, alpha=0.8)
    ax.axhline(0.0, color="white", ls="-", lw=0.5, alpha=0.35)
    ax.set_ylim(-W, TOP_E)
    ax.set_xticks([kd[0], kd[half], kd[-1]])
    if spine:
        for s in ax.spines.values():
            s.set_edgecolor(spine); s.set_linewidth(2.4)
    return im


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
    win = (E >= -W - 1e-9) & (E <= TOP_E + 1e-9)
    vmax = max(float(np.percentile(ds[t][f"A_{ck}"][:, win], 99.8)) for t, _ in TEXTURES for ck, _, _ in CUTS)
    for ri, (tex, tlab) in enumerate(TEXTURES):
        d = ds[tex]
        res = {ck: double_vhs(d[f"A_Co_{ck}"].astype(float), d["E_vals"].astype(float), int(d["k_half_index"])) for ck, _, _ in CUTS}
        for ci, (ck, clab, col) in enumerate(CUTS):
            a = fig.add_subplot(gs[ri, ci + 2])
            im1 = cut_panel(a, d, ck, W, vmax=vmax, spine=col)
            badge(a, res[ck])
            a.text(0.04, 0.96, tlab, transform=a.transAxes, ha="left", va="top", fontsize=10, fontweight="bold", color="white",
                   bbox=dict(boxstyle="round,pad=0.2", facecolor="#1a1a1a", edgecolor="white", alpha=0.85))
            if ri == 0:
                a.set_title(f"{clab}\n($K_{{co}} - M_{{co}} - K'_{{co}}$)", fontsize=11, fontweight="bold", pad=6)
            if ci == 0:
                a.set_ylabel("Energy (eV)", fontsize=11, fontweight="bold")
            else:
                a.set_yticklabels([])
            a.set_xticklabels([r"$K_{co}$", r"$M_{co}$", r"$K'_{co}$"] if ri == 2 else [])
    cax = fig.add_subplot(gs[:, 5]); cb1 = fig.colorbar(im1, cax=cax); cb1.set_label("1D Spectral Weight $A(k, E)$", fontweight="bold")
    fig.suptitle(f"{part}   ·   {label}", fontsize=16, fontweight="bold", y=0.965)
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
    fig.suptitle(f"{part}   ·   overview (each panel on its own colour scale)", fontsize=15, fontweight="bold")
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


def add_bookmarks(path, marks):
    """PDF outline (sidebar bookmarks) for easy browsing; skipped if pypdf is not installed."""
    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError:
        print("  (pypdf not installed: no bookmarks)")
        return
    w = PdfWriter()
    w.append(PdfReader(path))
    parents = {}
    for title, page, parent in marks:
        item = w.add_outline_item(title, page, parent=parents.get(parent))
        if parent is None:
            parents[title] = item
    w.page_mode = "/UseOutlines"
    with open(path, "wb") as f:
        w.write(f)


def main():
    ap = argparse.ArgumentParser()
    jroot = f"{BASE}/investigation12_tCo_Jco_scan_ARPES_results_{TAG}_mu{os.environ.get('INV12_MU', 'scaled')}_Jcanon"
    ap.add_argument("--jcanon", nargs="+", default=[jroot, jroot + "_twide"])
    ap.add_argument("--inv11", default=f"{BASE}/investigation11_Jco_scan_ARPES_results_{TAG}_muCo{abs(MU_CO_DRESSED):g}")
    ap.add_argument("--t-values", nargs="+", type=float, default=[0.04, 0.062, 0.08, 0.12],
                    help="|t_Co|/t1 values of part A (default: the set sent to the team, Dec 9)")
    ap.add_argument("--j-max", type=float, default=7.0, help="largest J_Co/|t_Co| of part B")
    ap.add_argument("--metrics", action="store_true", help="add the t_Co metrics page and investigation12_tscan_metrics.csv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tscan = {}
    for root in args.jcanon:                       # narrow and wide t_Co scans at canonical J_Co, one entry per t_Co
        for key, ds in load(root, "Inv12").items():
            tscan.setdefault(round(abs(float(ds["3Q"]["t_Co"])) / T1, 3), ds)
    want = {round(x, 3) for x in args.t_values}
    missing = sorted(want - set(tscan))
    tscan = {k: v for k, v in sorted(tscan.items()) if k in want}
    with_data = [r for r in args.jcanon if load(r, "Inv12")]
    # default: next to the newest t_Co results (the last root given that has data), e.g. ..._Jcanon_twide/plots/
    out = args.out or os.path.join((with_data or args.jcanon)[-1], "plots", "Inv12_Summary_DoubleVHS_tCo_and_Jco_scans.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    jscan = load(args.inv11, "Inv11")
    jscan = dict(sorted(((k, v) for k, v in jscan.items() if float(v["3Q"]["J_over_tCo"]) <= args.j_max + 1e-6),
                        key=lambda kv: float(kv[1]["3Q"]["J_over_tCo"])))
    if missing:
        print(f"  t_Co values without data: {missing}")
    if not tscan and not jscan:
        print("No data found."); return

    marks, page = [], 0
    with PdfPages(out) as pdf:
        partA = r"A. $t_{Co}$ scan at $J_{Co}$ = 28 meV"
        if tscan:
            titleA = "A. t_Co scan at J_Co = 28 meV"
            marks.append((titleA, page, None))
            head = {k: (rf"$|t_{{Co}}|/t_1$ = {k:g}", "(canonical)" if abs(k - T_CANON) < 5e-4 else
                        rf"($J_{{Co}}/|t_{{Co}}|$ = {float(v['3Q']['J_over_tCo']):.2f})") for k, v in tscan.items()}
            overview_page(pdf, tscan, partA, {k: f"{a}\n{b}" for k, (a, b) in head.items()})
            marks.append(("Overview", page, titleA)); page += 1
            if args.metrics:
                rows = tscan_metrics(tscan)
                metrics_page(pdf, rows, partA)
                marks.append(("Metrics", page, titleA)); page += 1
                with open(os.path.join(os.path.dirname(out), "investigation12_tscan_metrics.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            for k, ds in tscan.items():
                summary_page(pdf, ds, partA, " ".join(head[k]))
                marks.append((f"|t_Co|/t1 = {k:g}" + (" (canonical)" if abs(k - T_CANON) < 5e-4 else
                               f" (J/|t| = {float(ds['3Q']['J_over_tCo']):.2f})"), page, titleA)); page += 1
        partB = r"B. $J_{Co}$ scan at $t_{Co}$ = −43.4 meV (canonical)"
        if jscan:
            titleB = "B. J_Co scan at canonical t_Co"
            marks.append((titleB, page, None))
            head = {k: (rf"$J_{{Co}}/|t_{{Co}}|$ = {float(v['3Q']['J_over_tCo']):.3g}",
                        "(canonical)" if k == "Jco_canonical" else rf"($J_{{Co}}$ = {1e3 * float(v['3Q']['J_Co']):.0f} meV)")
                    for k, v in jscan.items()}
            overview_page(pdf, jscan, partB, {k: f"{a}\n{b}" for k, (a, b) in head.items()})
            marks.append(("Overview", page, titleB)); page += 1
            for k, ds in jscan.items():
                summary_page(pdf, ds, partB, " ".join(head[k]))
                marks.append((f"J/|t| = {float(ds['3Q']['J_over_tCo']):.3g}" + (" (canonical)" if k == "Jco_canonical" else
                               f" (J_Co = {1e3 * float(ds['3Q']['J_Co']):.0f} meV)"), page, titleB)); page += 1
        d = pdf.infodict()
        d["Title"] = "Double vHs: t_Co scan at canonical J_Co and J_Co scan at canonical t_Co (Co1/3TaS2 model)"
    add_bookmarks(out, marks)
    print(f"Saved {out}  ({page} pages; t_Co scan: {len(tscan)} values, J_Co scan: {len(jscan)} values)")


if __name__ == "__main__":
    main()
