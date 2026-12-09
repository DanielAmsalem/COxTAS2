# -*- coding: utf-8 -*-
"""
Investigation 11 plotter: J_Co scan of the Fermi surface and of the double vHs (3Q, 1Q, 2Q 120 deg).

Reads  <ROOT>/Inv11_<J>/ARPES_<J>_<texture>.npz   (investigation11_Jco_scan_ARPES.py)
Writes <ROOT>/plots/
  Summary_DoubleVHS_3Q_1Q_2Q_<J>.pdf   one per J_Co, in the layout of ___paper_results/Summary_DoubleVHS_3Q_1Q_2Q_*:
                                      3Q Fermi surface with the three K_co - M_co - K'_co cuts | 3 x 3 grid of cuts
                                      (rows 3Q, 1Q, 2Q 120 deg; columns 0, 60, 120 deg), E = -0.3 ... +0.3 eV
  Inv11_FermiSurface_vs_Jco.pdf       A(k, E_F), rows = textures, columns = J_Co (full photoemission weight)
  Inv11_FermiSurface_Co_vs_Jco.pdf    the same for the Co rows alone (gamma pockets)
  Inv11_cuts_vs_Jco_<texture>.pdf     rows = J_Co, columns = cuts, E = +/-0.3 eV; *_wide.pdf: E = +/-1 eV
  Inv11_EDC_at_M.pdf                  Co-projected energy distribution curve at M_co for every texture, cut and J_Co
  Inv11_doubleVHS_map.pdf             number of cuts with a double vHs, per texture and J_Co
  Inv11_gap_and_filling_vs_Jco.pdf    splitting at M_co (double-vHs cuts) and Co filling vs J_Co
  investigation11_doubleVHS.csv       per (J_Co, texture, cut): verdict, dip depth, branch energy, Co filling

Double-vHs criterion (automatic; the reference figure's badges were set by hand). On the Co-projected cut A_Co(k, E),
within the plotted window |E| <= 0.3 eV:
  1. Follow the brightest gamma branch from K_co to M_co and from K'_co to M_co, by continuity in energy (local maxima
     of A_Co above 8 % of the cut maximum over -1 ... +1 eV; at each k the brightest one within 12 meV of the previous energy, or
     the nearest within 30 meV when the supercell level hops). This is the lower gamma branch.
  2. P = E(M) - highest E on the flanks (40-70 % of the way from M to K or K'; the tracked branch is first passed
     through a 5-point running median). A single vHs is a dome: the branch
     peaks at M, P > max(3 meV, 0.15 * [E(M) - E(K)]). For the double test the flank reaches in to 10 % of the way
     (P_in, same definition over 10-70 %), because at small J_Co/|t_Co| the two maxima sit close to M (~20 % at
     J/|t| <= 0.5; investigation 12). A double vHs does not descend from K to the flanks (6 meV tolerance) and either
     dips at M (P_in <= -3 meV: inverse Mexican hat) or is capped flat by a gap at M (|P_in| <= 3 meV after rising
     >= 3 meV from K). Anything else (no Co branch in the window, a flat band, a valley at M) is "No vHs at M".
     A single dome is tested first, on the 40-70 % flank, so widening the double test cannot turn a dome into a double.
  3. Gap at M = distance from the lower branch at M to the next peak above it in the Co EDC at M (weight >= 25 % of
     the strongest peak there).
Validated on the canonical J_Co (L = 30): 3Q 3/3, 1Q 2/3 (60 deg cut single), 2Q 120 deg 0/3, J_Co = 0 single domes;
single domes have P = +12 ... +14 meV, gapped cuts P = -8 ... 0 meV.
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
from scipy.signal import find_peaks, medfilt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from canonical_params import TAG, MU_CO_DRESSED

BASE = "/home/amsalda/Co3rd_Ta_S2"
TEXTURES = [("3Q", "3Q"), ("1Q", "1Q"), ("2Q_120", r"2Q ($120^\circ$)")]
CUTS = [("0", r"$0^\circ$ Cut", "#FFD700"), ("60", r"$60^\circ$ Cut", "#00FFFF"), ("120", r"$120^\circ$ Cut", "#00FF00")]
EWIN, MAX_STEP, FLOOR, FLANK = 0.3, 0.012, 0.08, (0.4, 0.7)
P_ABS, P_REL, UPPER_W, K_TOL = 0.003, 0.15, 0.25, 0.006
FLANK_IN = 0.1
SERIES = {"3Q": ("#257de0", "o"), "1Q": ("#f47230", "s"), "2Q_120": ("#00b894", "^")}


def rotate_cw(v, deg):
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, s], [-s, c]]).dot(v)


def load(root):
    data = {}
    for f in sorted(glob.glob(os.path.join(root, "Inv11_*", "ARPES_*.npz"))):
        d = dict(np.load(f, allow_pickle=True))
        variant = os.path.basename(os.path.dirname(f))[len("Inv11_"):]
        data[(variant, str(d["texture"]))] = d
    return data


def _peaks(col, E, sel, floor):
    pk, _ = find_peaks(col[sel], height=floor)
    return E[sel][pk], col[sel][pk]


def _track(A, E, k0, k1, sel, floor):
    """Brightest branch at k0, followed to k1 by continuity in energy; out[i] is at k0 + i * step."""
    step = 1 if k1 > k0 else -1
    eps, amps = _peaks(A[k0], E, sel, floor)
    if len(eps) == 0:
        return None
    e = eps[int(np.argmax(amps))]
    out = [e]
    for k in range(k0 + step, k1 + step, step):
        eps, amps = _peaks(A[k], E, sel, floor)
        near = np.abs(eps - e) <= MAX_STEP
        if np.any(near):                       # the brightest peak within one step of the previous energy
            e = eps[near][int(np.argmax(amps[near]))]
        elif len(eps) and np.min(np.abs(eps - e)) <= 2.5 * MAX_STEP:
            e = eps[int(np.argmin(np.abs(eps - e)))]   # a discrete-level hop of the L = 30 supercell (steep bands)
        out.append(e)
    return np.array(out)


def double_vhs(A, E, half):
    """Verdict for one Co-projected cut A(k, E); see the module docstring."""
    n = A.shape[0]
    sel = np.where(np.abs(E) <= EWIN + 1e-9)[0]
    amax = float(A.max())          # whole -1 ... +1 eV range: weak hybridization tails of a far-away Co band stay below the floor
    nan = float("nan")
    res = {"status": "none", "P_meV": nan, "P_in_meV": nan, "rise_meV": nan, "E_K_meV": nan, "E_M_meV": nan, "gap_meV": nan, "M_peaks_meV": ""}
    if amax <= 0:
        return res
    left = _track(A, E, 0, half, sel, FLOOR * amax)            # left[i]  at k = i
    right = _track(A, E, n - 1, half, sel, FLOOR * amax)       # right[i] at k = n - 1 - i
    if left is None or right is None:
        return res
    left, right = medfilt(left, 5), medfilt(right, 5)          # removes single-point level hops of the tracker
    xs = np.linspace(FLANK[0], FLANK[1], 7)
    fl_left = left[[int(round(half * (1 - x))) for x in xs]]
    fl_right = right[[int(round((n - 1 - half) * (1 - x))) for x in xs]]
    e_K, e_M = 0.5 * (left[0] + right[0]), 0.5 * (left[-1] + right[-1])
    flank = max(fl_left.max(), fl_right.max())
    # for the double test the flank reaches in to 10 % of M -> K: at small J/|t| the two maxima sit close to M (~20 %)
    xi = np.linspace(FLANK_IN, FLANK[1], 13)
    flank_in = max(left[[int(round(half * (1 - x))) for x in xi]].max(), right[[int(round((n - 1 - half) * (1 - x))) for x in xi]].max())
    P, rise, P_in = e_M - flank, e_M - e_K, e_M - flank_in
    edc = A[half - 1:half + 2].mean(axis=0)
    eps, amps = _peaks(edc, E, sel, 0.0)
    keep = amps >= UPPER_W * amps.max() if len(amps) else []
    eps, amps = (eps[keep], amps[keep]) if len(amps) else (eps, amps)
    above = eps[eps > e_M + 0.005]
    res.update(P_meV=1e3 * P, P_in_meV=1e3 * P_in, rise_meV=1e3 * rise, E_K_meV=1e3 * e_K, E_M_meV=1e3 * e_M,
               gap_meV=1e3 * (above.min() - e_M) if len(above) else nan,
               M_peaks_meV=" ".join(f"{1e3 * e:.0f}" for e in eps))
    if P > max(P_ABS, P_REL * rise):
        res["status"] = "single"
    elif P_in <= P_ABS and flank_in >= e_K - K_TOL and (P_in <= -P_ABS or flank_in - e_K >= P_ABS):
        res["status"] = "double"   # inverse Mexican hat (dip at M), or a dome capped flat by a gap at M
    return res


BADGE = {"double": "#1b5e20", "single": "#b71c1c", "none": "#424242"}


def badge(ax, res, fs=10):
    if res["status"] == "double":
        txt = "Double VHS" + (f" (gap {res['gap_meV']:.0f} meV)" if np.isfinite(res["gap_meV"]) else "")
    elif res["status"] == "single":
        txt = "Single VHS (No Split)"
    else:
        txt = r"No $\gamma$ vHs at M within $\pm$0.3 eV"
    ax.text(0.5, 0.93, txt, transform=ax.transAxes, ha="center", va="top", fontsize=fs, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=BADGE[res["status"]], edgecolor="white", alpha=0.9))


def jlabel(d):
    return rf"$J_{{Co}}/|t_{{Co}}|$ = {float(d['J_over_tCo']):.3g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=f"{BASE}/investigation11_Jco_scan_ARPES_results_{TAG}_muCo{abs(MU_CO_DRESSED):g}")
    args = ap.parse_args()
    data = load(args.root)
    if not data:
        print(f"No investigation 11 data under {args.root}")
        return
    plot_dir = os.path.join(args.root, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    variants = sorted({v for v, _ in data}, key=lambda v: float(next(d["J_over_tCo"] for (vv, t), d in data.items() if vv == v)))
    any_d = next(iter(data.values()))
    E = any_d["E_vals"].astype(float); kd = any_d["k_dist"].astype(float); half = int(any_d["k_half_index"])
    kx, ky = any_d["kx_vals"], any_d["ky_vals"]
    K0 = np.array([float(any_d["k_path_x_0"][0]), float(any_d["k_path_y_0"][0])])
    hexagon = np.array([rotate_cw(K0, 60 * j) for j in range(7)])
    zoom = np.abs(E) <= 0.3 + 1e-9

    # ------------------------------------------------------------------ verdicts
    verdict, rows = {}, []
    for (v, tex), d in data.items():
        for ck, _, _ in CUTS:
            r = double_vhs(d[f"A_Co_{ck}"].astype(float), E, half)
            verdict[(v, tex, ck)] = r
            rows.append({"variant": v, "J_Co_eV": round(float(d["J_Co"]), 5), "J_over_tCo": round(float(d["J_over_tCo"]), 4),
                         "texture": tex, "cut_deg": ck, "verdict": r["status"], "gap_at_M_meV": round(r["gap_meV"], 1),
                         "P_meV": round(r["P_meV"], 1), "E_K_meV": round(r["E_K_meV"], 1), "E_M_meV": round(r["E_M_meV"], 1),
                         "Co_EDC_peaks_at_M_meV": r["M_peaks_meV"],
                         "n_Co_per_site": round(float(d["n_Co_per_site"]), 4)})
    rows.sort(key=lambda r: (r["J_over_tCo"], r["texture"], int(r["cut_deg"])))
    with open(os.path.join(plot_dir, "investigation11_doubleVHS.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # ------------------------------------------------------------------ per-J summaries (reference layout)
    K_DIST, E_GRID = np.meshgrid(kd, E[zoom], indexing="ij")
    ticks = [kd[0], kd[half], kd[-1]]
    for v in variants:
        if not all((v, t) in data for t, _ in TEXTURES):
            continue
        d3 = data[(v, "3Q")]
        fig = plt.figure(figsize=(18, 11.8))
        gs = gridspec.GridSpec(3, 6, width_ratios=[1.55, 0.10, 1.0, 1.0, 1.0, 0.05], wspace=0.14, hspace=0.22)
        ax = fig.add_subplot(gs[:, 0])
        im = ax.pcolormesh(kx, ky, d3["A_2D"], shading="auto", cmap="magma", rasterized=True)
        ax.plot(hexagon[:, 0], hexagon[:, 1], ":", color="white", lw=1.2, alpha=0.45)
        for ck, lab, col in CUTS:
            ax.plot(d3[f"k_path_x_{ck}"], d3[f"k_path_y_{ck}"], "--", color=col, lw=2.8, label=f"{lab} ($K - M - K'$)")
            ax.scatter(d3[f"k_path_x_{ck}"][half], d3[f"k_path_y_{ck}"][half], color=col, edgecolor="black", s=55, zorder=6)
        ax.set_aspect("equal"); ax.set_xlabel("$k_x$ ($1/a$)"); ax.set_ylabel("$k_y$ ($1/a$)")
        ax.set_title("2D ARPES Fermi Surface (3Q)\n& Superlattice $K - M - K'$ Cuts", fontsize=13, fontweight="bold", pad=10)
        ax.legend(loc="upper right", fontsize=9.5, framealpha=0.85, facecolor="#1a1a1a", labelcolor="white")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, orientation="horizontal"); cb.set_label(r"2D Spectral Weight $A(\mathbf{k}, E_F)$")
        vmax = max(float(np.max(data[(v, t)][f"A_{ck}"][:, zoom])) for t, _ in TEXTURES for ck, _, _ in CUTS)
        counts = {}
        for ri, (tex, tlab) in enumerate(TEXTURES):
            d = data[(v, tex)]
            counts[tex] = sum(verdict[(v, tex, ck)]["status"] == "double" for ck, _, _ in CUTS)
            for ci, (ck, clab, col) in enumerate(CUTS):
                a = fig.add_subplot(gs[ri, ci + 2])
                im1 = a.pcolormesh(K_DIST, E_GRID, d[f"A_{ck}"][:, zoom], shading="auto", cmap="magma", vmin=0, vmax=vmax, rasterized=True)
                a.axvline(kd[half], color="white", ls=":", lw=1.6, alpha=0.8)
                for s in a.spines.values():
                    s.set_edgecolor(col); s.set_linewidth(2.8)
                badge(a, verdict[(v, tex, ck)])
                a.text(0.95, 0.05, tlab, transform=a.transAxes, ha="right", va="bottom", fontsize=11, fontweight="bold", color="white",
                       bbox=dict(boxstyle="round,pad=0.25", facecolor="#1a1a1a", edgecolor="white", alpha=0.85))
                if ri == 0:
                    a.set_title(f"{clab} ($K_{{co}} - M_{{co}} - K'_{{co}}$)", fontsize=12, fontweight="bold", pad=8)
                if ci == 0:
                    a.set_ylabel("Energy (eV)", fontsize=11, fontweight="bold")
                else:
                    a.set_yticklabels([])
                a.set_xticks(ticks)
                a.set_xticklabels([r"$K_{\mathrm{co}}$", r"$M_{\mathrm{co}}$", r"$K'_{\mathrm{co}}$"] if ri == 2 else [])
        cax = fig.add_subplot(gs[:, 5]); cb1 = fig.colorbar(im1, cax=cax); cb1.set_label("1D Spectral Weight $A(k, E)$", fontweight="bold")
        fig.suptitle(f"Superlattice ARPES, canonical model, $J_{{Co}}$ = {float(d3['J_Co']):.3f} eV "
                     f"($J_{{Co}}/|t_{{Co}}|$ = {float(d3['J_over_tCo']):.3g}"
                     f"{', canonical' if v == 'Jco_canonical' else ''}):  double VHS in 3Q {counts['3Q']}/3, 1Q {counts['1Q']}/3, "
                     f"2Q (120°) {counts['2Q_120']}/3 cuts", fontsize=14, fontweight="bold", y=0.98)
        fig.savefig(os.path.join(plot_dir, f"Summary_DoubleVHS_3Q_1Q_2Q_{v}.pdf"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------ Fermi surfaces vs J
    for key, fname, ttl in (("A_2D", "Inv11_FermiSurface_vs_Jco.pdf", "full photoemission weight"),
                            ("A_2D_Co", "Inv11_FermiSurface_Co_vs_Jco.pdf", "Co rows only (gamma pockets)")):
        fig, axs = plt.subplots(3, len(variants), figsize=(3.0 * len(variants), 9.6), squeeze=False)
        for ri, (tex, tlab) in enumerate(TEXTURES):
            for ci, v in enumerate(variants):
                a = axs[ri, ci]; a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
                if (v, tex) not in data:
                    a.axis("off"); continue
                d = data[(v, tex)]; img = d[key]
                a.pcolormesh(kx, ky, img, shading="auto", cmap="magma", vmin=0, vmax=np.percentile(img, 99.7), rasterized=True)
                a.plot(hexagon[:, 0], hexagon[:, 1], ":", color="white", lw=0.9, alpha=0.5)
                if ri == 0:
                    a.set_title(jlabel(d) + ("\n(canonical)" if v == "Jco_canonical" else f"\n$J_{{Co}}$ = {float(d['J_Co']):.3f} eV"), fontsize=10)
                if ci == 0:
                    a.set_ylabel(tlab, fontsize=13, fontweight="bold")
        fig.suptitle(f"Investigation 11: $A(\\mathbf{{k}}, E_F)$ vs $J_{{Co}}$, {ttl} (each panel scaled to its 99.7th percentile)", fontsize=13)
        fig.tight_layout(); fig.savefig(os.path.join(plot_dir, fname), dpi=160); plt.close(fig)

    # ------------------------------------------------------------------ cuts vs J, per texture
    for tex, tlab in TEXTURES:
        for emax, suffix in ((0.3, ""), (1.0, "_wide")):
            win = np.abs(E) <= emax + 1e-9
            KD, EG = np.meshgrid(kd, E[win], indexing="ij")
            fig, axs = plt.subplots(len(variants), 3, figsize=(12, 2.6 * len(variants)), squeeze=False, sharex=True)
            for ri, v in enumerate(variants):
                if (v, tex) not in data:
                    continue
                d = data[(v, tex)]
                vmax = max(float(np.max(d[f"A_{ck}"][:, win])) for ck, _, _ in CUTS)
                for ci, (ck, clab, col) in enumerate(CUTS):
                    a = axs[ri, ci]
                    a.pcolormesh(KD, EG, d[f"A_{ck}"][:, win], shading="auto", cmap="magma", vmin=0, vmax=vmax, rasterized=True)
                    a.axvline(kd[half], color="white", ls=":", lw=1.2, alpha=0.8)
                    for s in a.spines.values():
                        s.set_edgecolor(col); s.set_linewidth(2.2)
                    if emax < 0.5:
                        badge(a, verdict[(v, tex, ck)], fs=8)
                    if ri == 0:
                        a.set_title(clab, fontsize=11)
                    if ci == 0:
                        a.set_ylabel(jlabel(d) + "\nE (eV)", fontsize=9)
                    a.set_xticks(ticks); a.set_xticklabels([r"$K_{co}$", r"$M_{co}$", r"$K'_{co}$"])
            fig.suptitle(f"Investigation 11: {tlab} cuts vs $J_{{Co}}$ (each row on its own colour scale)", fontsize=13)
            fig.tight_layout(); fig.savefig(os.path.join(plot_dir, f"Inv11_cuts_vs_Jco_{tex}{suffix}.pdf"), dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ EDC at M (Co rows)
    fig, axs = plt.subplots(3, 3, figsize=(15, 13), sharex=True)
    cmap = plt.get_cmap("viridis")
    for ri, (tex, tlab) in enumerate(TEXTURES):
        for ci, (ck, clab, col) in enumerate(CUTS):
            a = axs[ri, ci]
            for k, v in enumerate(variants):
                if (v, tex) not in data:
                    continue
                d = data[(v, tex)]
                edc = d[f"A_Co_{ck}"][half - 1:half + 2].mean(axis=0)
                win = np.abs(E) <= 0.3
                y = edc[win] / max(edc[win].max(), 1e-30)
                a.plot(E[win], y + 1.1 * k, color=cmap(k / max(len(variants) - 1, 1)), lw=1.3)
                a.text(0.31, 1.1 * k + 0.1, f"{float(d['J_over_tCo']):.3g}" + (" (c)" if v == "Jco_canonical" else ""), fontsize=8)
            a.axvline(0, color="k", lw=0.6, ls=":")
            a.set_title(f"{tlab}, {clab}", fontsize=11); a.set_yticks([])
            if ri == 2:
                a.set_xlabel("E (eV)")
    fig.suptitle("Investigation 11: Co-projected EDC at $M_{co}$ (normalized, offset by $J_{Co}/|t_{Co}|$; (c) = canonical)", fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv11_EDC_at_M.pdf"), dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ double-vHs map
    jvals = [float(next(d["J_over_tCo"] for (vv, tt), d in data.items() if vv == v)) for v in variants]
    fig, a = plt.subplots(figsize=(1.5 * len(variants) + 2, 3.8))
    M = np.full((3, len(variants)), np.nan)
    for ri, (tex, _) in enumerate(TEXTURES):
        for ci, v in enumerate(variants):
            if (v, tex) not in data:
                continue
            st = [verdict[(v, tex, ck)]["status"] for ck, _, _ in CUTS]
            if all(s == "none" for s in st):
                a.add_patch(plt.Rectangle((ci - 0.5, ri - 0.5), 1, 1, facecolor="#e0e0e0", edgecolor="white"))
                a.text(ci, ri, "no Co band\nin $\\pm$0.3 eV", ha="center", va="center", fontsize=8, color="#424242")
            else:
                M[ri, ci] = st.count("double")
                nn = st.count("none")
                a.text(ci, ri, f"{st.count('double')}/3" + (f"\n({nn} n/a)" if nn else ""), ha="center", va="center",
                       fontsize=12 if not nn else 10, fontweight="bold", color="white" if M[ri, ci] >= 2 else "black")
    a.imshow(np.ma.masked_invalid(M), cmap="Greens", vmin=-0.5, vmax=3, aspect="auto")
    a.set_xlim(-0.5, len(variants) - 0.5); a.set_ylim(2.5, -0.5)
    a.set_yticks(range(3)); a.set_yticklabels([t for _, t in TEXTURES])
    a.set_xticks(range(len(variants)))
    a.set_xticklabels([f"{j:.3g}" + ("\n(canonical)" if v == "Jco_canonical" else "") for j, v in zip(jvals, variants)])
    a.set_xlabel(r"$J_{Co}/|t_{Co}|$")
    a.set_title("Cuts with a double vHs at $M_{co}$ (automatic criterion; n/a = no vHs of a Co branch at M)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv11_doubleVHS_map.pdf"), dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ splitting at M and Co filling vs J
    unit_meV = 1e3 * float(any_d["J_unit_tCo"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    jdbl = [float(data[(v, tx)]["J_over_tCo"]) for (v, tx, ck), r in verdict.items() if r["status"] == "double"] or [max(jvals)]
    jgrid = np.linspace(0, max(jdbl), 200)
    a1.plot(jgrid, 2 * jgrid * unit_meV, ls="--", color="#9e9e9e", lw=1.2)
    a1.text(jgrid[-1] * 0.98, 2 * jgrid[-1] * unit_meV * 0.98, "$2J_{Co}$", ha="right", va="top", color="#616161")
    a1.set_xlim(-0.2, max(jdbl) * 1.05 + 0.2)
    for tex, tlab in TEXTURES:
        col, mk = SERIES[tex]
        xs, gs_ = [], []
        for v in variants:
            if (v, tex) not in data:
                continue
            g = [verdict[(v, tex, ck)]["gap_meV"] for ck, _, _ in CUTS if verdict[(v, tex, ck)]["status"] == "double"]
            g = [x for x in g if np.isfinite(x)]
            if g:
                xs.append(float(data[(v, tex)]["J_over_tCo"])); gs_.append(np.mean(g))
        o = np.argsort(xs)
        a1.plot(np.array(xs)[o], np.array(gs_)[o], marker=mk, color=col, lw=2, ms=8, label=tlab)
        jj = [float(data[(v, tex)]["J_over_tCo"]) for v in variants if (v, tex) in data]
        nn = [float(data[(v, tex)]["n_Co_per_site"]) for v in variants if (v, tex) in data]
        o = np.argsort(jj)
        a2.plot(np.array(jj)[o], np.array(nn)[o], marker=mk, color=col, lw=2, ms=8, label=tlab)
    a1.set_xlabel(r"$J_{Co}/|t_{Co}|$"); a1.set_ylabel("splitting at $M_{co}$ (meV)")
    a1.set_title("Lower $\\gamma$ branch to the next Co peak above it at $M_{co}$\n"
                 "(cuts with a double vHs; at large $J_{Co}$ this is the exchange splitting)", fontsize=10)
    a1.set_ylim(bottom=0)
    a2.axhline(1.0, color="#9e9e9e", ls=":", lw=1)
    a2.set_xlabel(r"$J_{Co}/|t_{Co}|$"); a2.set_ylabel(r"$n_{Co}$ (electrons per Co)")
    a2.set_title("Co filling (1 = half filled: $E_F$ in the Co exchange gap, no $\\gamma$ pockets)", fontsize=10)
    for a in (a1, a2):
        a.grid(alpha=0.25); a.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv11_gap_and_filling_vs_Jco.pdf"), dpi=150); plt.close(fig)
    print(f"Saved investigation 11 plots to {plot_dir}")
    for r in rows:
        print(f"  J/|tCo|={r['J_over_tCo']:<6} {r['texture']:7s} cut {r['cut_deg']:>3}: {r['verdict']:6s} P={r['P_meV']:6.1f}  "
              f"gap={r['gap_at_M_meV']:6.1f}  E_K={r['E_K_meV']:6.1f}  E_M={r['E_M_meV']:6.1f} meV  EDC(M): {r['Co_EDC_peaks_at_M_meV']}  n_Co={r['n_Co_per_site']}")


if __name__ == "__main__":
    main()
