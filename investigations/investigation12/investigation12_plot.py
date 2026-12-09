# -*- coding: utf-8 -*-
"""
Investigation 12 plotter: the double-vHs splitting at M_co as a function of both J_Co and t_Co.

Reads  <ROOT>/Inv12_t<t/t1>_J<J/|t_Co|>/ARPES_<...>_<texture>.npz   (investigation12_tCo_Jco_scan_ARPES.py)
Writes <ROOT>/plots/
  Inv12_cuts_grid_<texture>.pdf        rows = t_Co / t1, columns = J_Co / |t_Co|; the 0 deg K_co - M_co - K'_co cut
                                       (a gapped cut for every texture that has one), |E| <= 0.25 eV, with the badge
  Inv12_splitting_vs_J_and_tCo.pdf     splitting at M vs J_Co (eV) and the same in units of |t_Co| (scaling test);
                                       rows 3Q and 1Q
  Inv12_vHs_shape_vs_J_and_tCo.pdf    depth of the inverse Mexican hat (/|t_Co|) and where its two maxima sit, vs J_Co/|t_Co|
  investigation12_shape.csv            the same numbers
  Inv12_band_vs_tCo.pdf                the bare gamma dome (J_Co = 0): E(K), E(M) and the K -> M rise vs t_Co; Co filling
  Inv12_doubleVHS_map.pdf              cuts with a double vHs, per texture, t_Co and J_Co (with the splitting)
  Inv12_FermiSurface_3Q.pdf            A(k, E_F) of the 3Q texture, full weight and Co rows only, t_Co x J_Co
  investigation12_splitting.csv        per (t_Co, J_Co, texture, cut): verdict, splitting, dip P, E(K), E(M), n_Co, mu_Co
  investigation12_fit.csv              per texture: least-squares fit  splitting = J_Co (a + b J_Co / |t_Co|)

First-order picture (degenerate perturbation theory at the three M_co points, which the ordering vectors couple:
M_a + Q_b = M_c): 3Q, with S = (e^{iQ1 r}, e^{iQ2 r}, e^{iQ3 r}) / sqrt(3), gives H_M = (J_Co / sqrt 3) sum_j sigma_j (x) T_j with
eigenvalues -J, 0, +J (each twice), so three levels J apart; 1Q gives E_M +/- J on the two coupled cuts (splitting 2 J) and
nothing on the third; the 120 deg order (Q at K) does not couple the M points at first order.

The double-vHs criterion and the splitting are those of investigation11_plot.py (imported): the lower gamma branch
followed from K and K' to M on the Co-projected cut; "splitting" is the distance from that branch at M to the next
Co peak above it.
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
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for p in (_ROOT, os.path.join(os.path.dirname(_HERE), "investigation11")):
    if p not in sys.path:
        sys.path.insert(0, p)
from canonical_params import TAG
from investigation11_plot import double_vhs, badge, rotate_cw, TEXTURES, CUTS, _track, EWIN, FLOOR
from scipy.signal import medfilt

BASE = "/home/amsalda/Co3rd_Ta_S2"
T_CANON = 0.062
# one hue, light -> dark with t_Co (an ordered magnitude); marker shapes as a second encoding
T_STYLE = {0.055: ("#6aabf1", "o"), 0.06: ("#338ced", "s"), 0.062: ("#2370cd", "D"), 0.07: ("#1757ac", "^"), 0.075: ("#0e3d7e", "v")}


def brim_fraction(A, E, kd, half):
    """Where the lower gamma branch peaks, as |k_max - M| / |K - M| (mean of both sides; centre of the top plateau)."""
    n = A.shape[0]
    sel = np.where(np.abs(E) <= EWIN + 1e-9)[0]
    out = []
    for k0, ks in ((0, np.arange(0, half + 1)), (n - 1, np.arange(n - 1, half - 1, -1))):
        tr = _track(A, E, k0, half, sel, FLOOR * float(A.max()))
        if tr is None:
            return float("nan")
        tr = medfilt(tr, 5)
        top = ks[tr >= tr.max() - 1e-6]
        out.append(np.mean(np.abs(kd[top] - kd[half])) / abs(kd[half] - kd[k0]))
    return float(np.mean(out))


def tlabel(t):
    return rf"$|t_{{Co}}|/t_1$ = {t:g}" + (" (canonical)" if abs(t - T_CANON) < 1e-9 else "")


def load(root):
    data = {}
    for f in sorted(glob.glob(os.path.join(root, "Inv12_*", "ARPES_*.npz"))):
        d = dict(np.load(f, allow_pickle=True))
        t = round(float(d["t_over_t1"]), 4)
        j = round(float(d["J_over_tCo"]), 3)
        data[(t, j, str(d["texture"]))] = d
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=None, help="results folder (default: the cluster folder for INV12_MU)")
    ap.add_argument("--mu", default=os.environ.get("INV12_MU", "scaled"), choices=["scaled", "fixed"])
    args = ap.parse_args()
    root = args.root or f"{BASE}/investigation12_tCo_Jco_scan_ARPES_results_{TAG}_mu{args.mu}"
    data = load(root)
    if not data:
        print(f"No investigation 12 data under {root}")
        return
    plot_dir = os.path.join(root, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    ts = sorted({k[0] for k in data})
    js = sorted({k[1] for k in data})
    any_d = next(iter(data.values()))
    E = any_d["E_vals"].astype(float); kd = any_d["k_dist"].astype(float); half = int(any_d["k_half_index"])
    T1 = abs(float(any_d["t_Co"])) / float(any_d["t_over_t1"])

    # ------------------------------------------------------------------ verdicts + CSV
    verdict, rows = {}, []
    for (t, j, tex), d in data.items():
        for ck, _, _ in CUTS:
            r = double_vhs(d[f"A_Co_{ck}"].astype(float), E, half)
            verdict[(t, j, tex, ck)] = r
            rows.append({"t_over_t1": t, "t_Co_eV": round(float(d["t_Co"]), 5), "J_over_tCo": j,
                         "J_Co_eV": round(float(d["J_Co"]), 5), "mu_Co_eV": round(float(d["mu_Co"]), 5),
                         "texture": tex, "cut_deg": ck, "verdict": r["status"], "splitting_at_M_meV": round(r["gap_meV"], 1),
                         "P_meV": round(r["P_meV"], 1), "E_K_meV": round(r["E_K_meV"], 1), "E_M_meV": round(r["E_M_meV"], 1),
                         "Co_EDC_peaks_at_M_meV": r["M_peaks_meV"], "n_Co_per_site": round(float(d["n_Co_per_site"]), 4)})
    rows.sort(key=lambda r: (r["t_over_t1"], r["J_over_tCo"], r["texture"], int(r["cut_deg"])))
    with open(os.path.join(plot_dir, "investigation12_splitting.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def split(t, j, tex):
        """Mean splitting (meV) over the cuts with a double vHs, or nan."""
        g = [verdict[(t, j, tex, ck)]["gap_meV"] for ck, _, _ in CUTS
             if (t, j, tex, ck) in verdict and verdict[(t, j, tex, ck)]["status"] == "double"]
        g = [x for x in g if np.isfinite(x)]
        return float(np.mean(g)) if g else float("nan")

    # ------------------------------------------------------------------ cut grids
    win = np.abs(E) <= 0.25 + 1e-9
    KD, EG = np.meshgrid(kd, E[win], indexing="ij")
    for tex, tlab in TEXTURES:
        fig, axs = plt.subplots(len(ts), len(js), figsize=(3.9 * len(js), 2.9 * len(ts)), squeeze=False, sharex=True, sharey=True)
        for ri, t in enumerate(ts):
            for ci, j in enumerate(js):
                a = axs[ri, ci]
                if (t, j, tex) not in data:
                    a.axis("off"); continue
                d = data[(t, j, tex)]
                img = d["A_0"][:, win]
                a.pcolormesh(KD, EG, img, shading="auto", cmap="magma", vmin=0, vmax=float(img.max()), rasterized=True)
                a.axvline(kd[half], color="white", ls=":", lw=1.2, alpha=0.8)
                a.axhline(0, color="white", ls="-", lw=0.5, alpha=0.4)
                badge(a, verdict[(t, j, tex, "0")], fs=8)
                a.text(0.03, 0.04, f"$J_{{Co}}$ = {1e3 * float(d['J_Co']):.0f} meV, $n_{{Co}}$ = {float(d['n_Co_per_site']):.2f}",
                       transform=a.transAxes, fontsize=8, color="white")
                if ri == 0:
                    a.set_title(rf"$J_{{Co}}/|t_{{Co}}|$ = {j:g}", fontsize=12)
                if ci == 0:
                    a.set_ylabel(tlabel(t) + "\nE (eV)", fontsize=9)
                a.set_xticks([kd[0], kd[half], kd[-1]]); a.set_xticklabels([r"$K_{co}$", r"$M_{co}$", r"$K'_{co}$"])
        fig.suptitle(f"Investigation 12: {tlab}, $0^\\circ$ cut ($K_{{co}} - M_{{co}} - K'_{{co}}$), full photoemission weight "
                     f"(each panel on its own colour scale; $\\mu_{{Co}}$ {args.mu})", fontsize=12)
        fig.tight_layout(); fig.savefig(os.path.join(plot_dir, f"Inv12_cuts_grid_{tex}.pdf"), dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ splitting vs J and t_Co (+ fit)
    fits = []
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9))
    LO = {"3Q": 1.0, "1Q": 2.0}   # first-order splitting at M in units of J_Co (degenerate perturbation theory, see docstring)
    for ri, tex in enumerate(["3Q", "1Q"]):
        a1, a2 = axs[ri]
        X, Y = [], []
        for t in ts:
            col, mk = T_STYLE.get(round(t, 3), ("#2370cd", "o"))
            jj = [j for j in js if j > 0 and np.isfinite(split(t, j, tex))]
            if not jj:
                continue
            tco_meV = 1e3 * t * T1
            Jm = np.array([j * tco_meV for j in jj]); S = np.array([split(t, j, tex) for j in jj])
            a1.plot(Jm, S, marker=mk, color=col, lw=2, ms=8, label=tlabel(t))
            a2.plot(jj, S / tco_meV, marker=mk, color=col, lw=2, ms=8, label=tlabel(t))

            X += [(Jm_, Jm_ / tco_meV) for Jm_ in Jm]; Y += list(S)
        if len(Y) >= 2:
            A = np.array([[x[0], x[0] * x[1]] for x in X]); coef, *_ = np.linalg.lstsq(A, np.array(Y), rcond=None)
            rms = float(np.sqrt(np.mean((A @ coef - np.array(Y)) ** 2)))
            fits.append({"texture": tex, "a": round(float(coef[0]), 3), "b": round(float(coef[1]), 3), "rms_meV": round(rms, 1), "n_points": len(Y)})
            a1.text(0.03, 0.97, f"fit: splitting = $J_{{Co}}$ ({coef[0]:.2f} + {coef[1]:.2f} $J_{{Co}}/|t_{{Co}}|$), rms {rms:.1f} meV",
                    transform=a1.transAxes, va="top", fontsize=9)
        xg = np.linspace(0, max([x[0] for x in X] or [1]) * 1.05, 50)
        lo = LO[tex]
        a1.plot(xg, lo * xg, ls="--", color="#9e9e9e", lw=1.2)
        a1.text(xg[-1], lo * xg[-1], (" $J_{Co}$" if lo == 1 else " $2J_{Co}$") + " (first order)", color="#616161", va="center", fontsize=9)
        jg = np.linspace(0, max(js) * 1.05, 20)
        a2.plot(jg, lo * jg, ls="--", color="#9e9e9e", lw=1.2)

        a1.set_xlabel(r"$J_{Co}$ (meV)"); a1.set_ylabel(f"{tex}: splitting at $M_{{co}}$ (meV)")
        a2.set_xlabel(r"$J_{Co}/|t_{Co}|$"); a2.set_ylabel(r"splitting / $|t_{Co}|$")
        a1.set_title(f"{tex}: splitting vs $J_{{Co}}$", fontsize=11)
        a2.set_title(f"{tex}: in units of $|t_{{Co}}|$ (points on one curve = pure scaling with $t_{{Co}}$)", fontsize=11)
        for a in (a1, a2):
            a.grid(alpha=0.25); a.set_ylim(bottom=0); a.set_xlim(left=0)
        a2.legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(f"Investigation 12: double-vHs splitting at $M_{{co}}$ vs $J_{{Co}}$ and $t_{{Co}}$ "
                 f"(mean over the cuts with a double vHs; $\\mu_{{Co}}$ {args.mu})", fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv12_splitting_vs_J_and_tCo.pdf"), dpi=150); plt.close(fig)
    if fits:
        with open(os.path.join(plot_dir, "investigation12_fit.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(fits[0])); w.writeheader(); w.writerows(fits)

    # ------------------------------------------------------------------ shape of the double vHs: dip depth and brim position
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9))
    shape_rows = []
    for ri, tex in enumerate(["3Q", "1Q"]):
        a1, a2 = axs[ri]
        for t in ts:
            col, mk = T_STYLE.get(round(t, 3), ("#2370cd", "o"))
            tco_meV = 1e3 * t * T1
            xs, dips, brims = [], [], []
            for j in js:
                cuts = [ck for ck, _, _ in CUTS if (t, j, tex, ck) in verdict and verdict[(t, j, tex, ck)]["status"] == "double"]
                if j == 0 or not cuts:
                    continue
                d = data[(t, j, tex)]
                dip = -np.mean([verdict[(t, j, tex, ck)]["P_meV"] for ck in cuts])
                bf = np.mean([brim_fraction(d[f"A_Co_{ck}"].astype(float), E, kd, half) for ck in cuts])
                xs.append(j); dips.append(dip / tco_meV); brims.append(bf)
                shape_rows.append({"texture": tex, "t_over_t1": t, "J_over_tCo": j, "dip_meV": round(dip, 1),
                                   "dip_over_tCo": round(dip / tco_meV, 3), "brim_fraction_of_KM": round(bf, 3)})
            a1.plot(xs, dips, marker=mk, color=col, lw=2, ms=8, label=tlabel(t))
            a2.plot(xs, brims, marker=mk, color=col, lw=2, ms=8, label=tlabel(t))
        a1.set_xlabel(r"$J_{Co}/|t_{Co}|$"); a1.set_ylabel(r"dip of the lower branch at M / $|t_{Co}|$")
        a1.set_title(f"{tex}: depth of the inverse Mexican hat", fontsize=11)
        a2.set_xlabel(r"$J_{Co}/|t_{Co}|$"); a2.set_ylabel(r"$|k_\mathrm{max} - M|$ / $|K - M|$")
        a2.set_title(f"{tex}: where the two vHs maxima sit (fraction of the way from M to K)", fontsize=11)
        for a in (a1, a2):
            a.grid(alpha=0.25); a.set_xlim(left=0); a.set_ylim(bottom=0)
        a2.legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(f"Investigation 12: shape of the double vHs vs $J_{{Co}}/|t_{{Co}}|$ (Co-projected cuts with a double vHs; $\\mu_{{Co}}$ {args.mu})", fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv12_vHs_shape_vs_J_and_tCo.pdf"), dpi=150); plt.close(fig)
    if shape_rows:
        with open(os.path.join(plot_dir, "investigation12_shape.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(shape_rows[0])); w.writeheader(); w.writerows(shape_rows)

    # ------------------------------------------------------------------ bare dome and filling vs t_Co
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    if all((t, 0.0, "3Q") in data for t in ts):
        eK = [verdict[(t, 0.0, "3Q", "0")]["E_K_meV"] for t in ts]
        eM = [verdict[(t, 0.0, "3Q", "0")]["E_M_meV"] for t in ts]
        a1.plot(ts, eK, marker="o", color="#257de0", lw=2, ms=8, label=r"$E(K_{co})$")
        a1.plot(ts, eM, marker="s", color="#f47230", lw=2, ms=8, label=r"$E(M_{co})$ (dome top)")
        a1.plot(ts, np.array(eM) - np.array(eK), marker="^", color="#00b894", lw=2, ms=8, label=r"rise $K \to M$")
    a1.axvline(T_CANON, color="#9e9e9e", ls=":", lw=1)
    a1.set_xlabel(r"$|t_{Co}|/t_1$"); a1.set_ylabel("meV"); a1.set_title(r"Bare $\gamma$ dome ($J_{Co}$ = 0, 3Q, Co-projected 0° cut)", fontsize=11)
    for k, (j, mk) in enumerate(zip(js, ["o", "s", "^"])):
        nn = [float(data[(t, j, "3Q")]["n_Co_per_site"]) if (t, j, "3Q") in data else np.nan for t in ts]
        a2.plot(ts, nn, marker=mk, color=["#257de0", "#f47230", "#00b894"][k % 3], lw=2, ms=8, label=rf"$J_{{Co}}/|t_{{Co}}|$ = {j:g}")
    a2.axvline(T_CANON, color="#9e9e9e", ls=":", lw=1)
    a2.set_xlabel(r"$|t_{Co}|/t_1$"); a2.set_ylabel(r"$n_{Co}$ (electrons per Co, 3Q)"); a2.set_title("Co filling", fontsize=11)
    for a in (a1, a2):
        a.grid(alpha=0.25); a.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Investigation 12: what $t_{{Co}}$ does on its own ($\\mu_{{Co}}$ {args.mu}; dotted line: canonical)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv12_band_vs_tCo.pdf"), dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ double-vHs map
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for a, (tex, tlab) in zip(axs, TEXTURES):
        M = np.full((len(ts), len(js)), np.nan)
        for ri, t in enumerate(ts):
            for ci, j in enumerate(js):
                if (t, j, tex) not in data:
                    continue
                st = [verdict[(t, j, tex, ck)]["status"] for ck, _, _ in CUTS]
                M[ri, ci] = st.count("double")
                s = split(t, j, tex)
                a.text(ci, ri, f"{st.count('double')}/3" + (f"\n{s:.0f} meV" if np.isfinite(s) else ""), ha="center", va="center",
                       fontsize=10, fontweight="bold", color="white" if M[ri, ci] >= 2 else "black")
        a.imshow(M, cmap="Greens", vmin=-0.5, vmax=3, aspect="auto")
        a.set_xticks(range(len(js))); a.set_xticklabels([f"{j:g}" for j in js]); a.set_xlabel(r"$J_{Co}/|t_{Co}|$")
        a.set_yticks(range(len(ts))); a.set_yticklabels([f"{t:g}" + (" (canonical)" if abs(t - T_CANON) < 1e-9 else "") for t in ts])
        a.set_title(tlab, fontsize=12)
    axs[0].set_ylabel(r"$|t_{Co}|/t_1$")
    fig.suptitle("Investigation 12: cuts with a double vHs at $M_{co}$ and the mean splitting (automatic criterion of investigation 11)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv12_doubleVHS_map.pdf"), dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ 3Q Fermi surfaces
    kx, ky = any_d["kx_vals"], any_d["ky_vals"]
    K0 = np.array([float(any_d["k_path_x_0"][0]), float(any_d["k_path_y_0"][0])])
    hexagon = np.array([rotate_cw(K0, 60 * k) for k in range(7)])
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(os.path.join(plot_dir, "Inv12_FermiSurface_3Q.pdf")) as pdf:
        for key, ttl in (("A_2D", "full photoemission weight"), ("A_2D_Co", "Co rows only (gamma pockets)")):
            fig, axs = plt.subplots(len(js), len(ts), figsize=(3.0 * len(ts), 3.2 * len(js)), squeeze=False)
            for ri, j in enumerate(js):
                for ci, t in enumerate(ts):
                    a = axs[ri, ci]; a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
                    if (t, j, "3Q") not in data:
                        a.axis("off"); continue
                    img = data[(t, j, "3Q")][key]
                    a.pcolormesh(kx, ky, img, shading="auto", cmap="magma", vmin=0, vmax=np.percentile(img, 99.7), rasterized=True)
                    a.plot(hexagon[:, 0], hexagon[:, 1], ":", color="white", lw=0.9, alpha=0.5)
                    if ri == 0:
                        a.set_title(tlabel(t), fontsize=9)
                    if ci == 0:
                        a.set_ylabel(rf"$J_{{Co}}/|t_{{Co}}|$ = {j:g}", fontsize=11)
            fig.suptitle(f"Investigation 12: 3Q $A(\\mathbf{{k}}, E_F)$, {ttl} (each panel scaled to its 99.7th percentile)", fontsize=12)
            fig.tight_layout(); pdf.savefig(fig, dpi=150); plt.close(fig)

    print(f"Saved investigation 12 plots to {plot_dir}")
    for r in rows:
        if r["cut_deg"] == "0" or r["texture"] == "1Q":
            print(f"  t/t1={r['t_over_t1']:<6} J/|tCo|={r['J_over_tCo']:<4} {r['texture']:7s} cut {r['cut_deg']:>3}: {r['verdict']:6s} "
                  f"split={r['splitting_at_M_meV']:6.1f}  P={r['P_meV']:6.1f}  E_K={r['E_K_meV']:6.1f}  E_M={r['E_M_meV']:6.1f}  n_Co={r['n_Co_per_site']}")
    for f_ in fits:
        print("  fit", f_)


if __name__ == "__main__":
    main()
