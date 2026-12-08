# -*- coding: utf-8 -*-
"""
Investigation 9 plotter: anatomy of the zfAMR ripples.

Reads  <ROOT>/Inv9_<task>_broken_3Q_eta<eta>_h<h>_chi100_L<L>/results_Inv9_<task>_..._phi<phi>.json
Writes <ROOT>/plots/
  Inv9_ripple_anatomy.pdf   full model, h = 40 and 50 T, phi = 0: AMR with maxima; reconstructions from harmonics
                            m <= 4, 8, 10, 12; the parts even / odd under the mirror theta_sim -> 90 - theta_sim;
                            the harmonic spectrum
  Inv9_robustness.pdf       h = 50 T: eta = 0.010 / 0.015 / 0.020 eV and L = 30 / 36; h = 40 T: L = 30 / 36
  Inv9_coupling_grid.pdf    t_perp (rows) x V_CoTa (columns) at h = 50 T, phi = 0, maxima marked
  Inv9_projection.pdf       full vs exchange projections (Ta z / Co z, Ta z / Co full, Ta xy / Co full), phi = 0 and 90,
                            with the deviation from period 90 deg (exactly zero expected for z / z)
  Inv9_torque.pdf           omega_T0(theta) and the torque analogue -d omega / d theta, single domain and averaged over the
                            three C3-related domains; spacing of the maxima
  investigation9_summary.csv one row per task and phi in {0, 90}
Angles: simulation frame theta_sim (theta_exp = theta_sim - 90). AMR = (rho - <rho>) / <rho> in %, Hall-free unless
stated (the Fermi-sea sigma_xy^anti is dropped; it is not smooth in the canting).
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)   # investigations/ (amr_tools.py) and the repository root (canonical_params.py)
from amr_tools import (load_phi_json, rho_phi, amr, harmonics, reconstruct, maxima_half, truncation_order,
                       mirror_split, period_split, domain_average, torque, maxima, spacings, to_exp)
from canonical_params import TAG, MU_CO_DRESSED

BASE = "/home/amsalda/Co3rd_Ta_S2"


def load_tasks(root):
    tasks = {}
    for folder in sorted(glob.glob(os.path.join(root, "Inv9_*"))):
        m = re.match(r"Inv9_(.+)_broken_3Q_eta([0-9.]+)_h([0-9.]+)_chi([0-9.]+)_L(\d+)$", os.path.basename(folder))
        if not m:
            continue
        d0 = load_phi_json(folder, 0)
        if d0 is None:
            continue
        name, L = m.group(1), int(m.group(5))
        tasks[(name, L)] = {"folder": folder, "md": d0[0], "th": d0[1], "arr": d0[2]}
    return tasks


def curve(task, phi, hall=False):
    return amr(rho_phi(task["arr"], phi, hall=hall))


def fmt_max(ms):
    return " ".join(f"{p:.0f}({v:+.0f})" for p, v in ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=f"{BASE}/investigation9_ripples_results_{TAG}_muCo{abs(MU_CO_DRESSED):g}")
    ap.add_argument("--main-L", type=int, default=30, help="cluster size of the main task set")
    ap.add_argument("--check-L", type=int, default=36, help="cluster size of the finite-size check")
    args = ap.parse_args()
    LM, LC = args.main_L, args.check_L
    tasks = load_tasks(args.root)
    if not tasks:
        print(f"No Inv9 task folders with data under {args.root}")
        return
    plot_dir = os.path.join(args.root, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    print(f"Loaded {len(tasks)} tasks: {sorted(tasks)}")
    full = {40: tasks.get(("full_h40", LM)), 50: tasks.get(("grid_tperp0.065_V0.07_h50", LM))}

    # ---------------------------------------------------------------------------------------------- summary CSV
    rows = []
    for (name, L), t in sorted(tasks.items()):
        th = t["th"]
        for phi in (0, 90):
            y = curve(t, phi)
            yh = curve(t, phi, hall=True)
            H = harmonics(th, y, 20)
            y90, y180 = period_split(th, y)
            ev, od = mirror_split(th, y)
            row = {"task": name, "L": L, "eta": t["md"]["eta_0"], "h_tesla": t["md"]["h_tesla"],
                   "c_canting": round(t["md"].get("c_canting", 0.0), 4), "t_perp": t["md"]["t_perp"],
                   "V_CoTa": t["md"]["V_CoTa"], "exch_Ta": t["md"].get("exch_Ta", "full"), "exch_Co": t["md"].get("exch_Co", "full"),
                   "phi": phi, "n_theta": len(th), "ptp_pct": round(np.ptp(y), 3),
                   "maxima_sim": fmt_max(maxima_half(th, y)),
                   "maxima_exp": " ".join(f"{to_exp(p):.0f}" for p, _ in maxima_half(th, y)),
                   "maxima_with_hall_sim": fmt_max(maxima_half(th, yh)),
                   "truncation_order": truncation_order(th, y),
                   "period90_part_ptp": round(np.ptp(y90), 3), "period180_part_ptp": round(np.ptp(y180), 3),
                   "mirror_even_ptp": round(np.ptp(ev), 3), "mirror_odd_ptp": round(np.ptp(od), 3),
                   "mirror_even_maxima_sim": fmt_max(maxima_half(th, ev))}
            for m in range(2, 21, 2):
                row[f"A{m}"] = round(H[m][0], 4) if m in H else ""
            if "omega_T0" in t["arr"]:
                tq = torque(th, t["arr"]["omega_T0"])
                tqa = domain_average(th, tq)
                row["torque_maxima_sim"] = " ".join(f"{p:.0f}" for p, _ in maxima(th, tq, 0.02))
                row["torque_spacings"] = " ".join(str(s) for s in spacings([p for p, _ in maxima(th, tq, 0.02)]))
                row["torque3dom_maxima_sim"] = " ".join(f"{p:.0f}" for p, _ in maxima(th, tqa, 0.02))
            rows.append(row)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(plot_dir, "investigation9_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # ---------------------------------------------------------------------------------------------- anatomy
    avail = [(h, t) for h, t in full.items() if t is not None]
    if avail:
        fig, ax = plt.subplots(len(avail), 4, figsize=(20, 4.2 * len(avail)), squeeze=False)
        for i, (h, t) in enumerate(avail):
            th = t["th"]; y = curve(t, 0)
            ax[i, 0].plot(th, y, "k-", lw=1.6)
            for p, v in maxima_half(th, y):
                ax[i, 0].plot([p, p + 180], [v, v], "rv")
            ax[i, 0].set_title(f"full model, h = {h} T, phi = 0: maxima (sim) {fmt_max(maxima_half(th, y))}", fontsize=8)
            for M, col in ((4, "C0"), (8, "C1"), (10, "C2"), (12, "C3")):
                ax[i, 1].plot(th, reconstruct(th, y, range(2, M + 1, 2)), color=col, lw=1, label=f"m <= {M}")
            ax[i, 1].plot(th, y, "k--", lw=0.8, label="full")
            ax[i, 1].set_title(f"harmonic truncation (all maxima reproduced from m <= {truncation_order(th, y)})", fontsize=9)
            ax[i, 1].legend(fontsize=7)
            ev, od = mirror_split(th, y)
            ax[i, 2].plot(th, ev, "C0", label="even: f(sin 2theta)")
            ax[i, 2].plot(th, od, "C3", label="odd: cos 2theta x g(sin 2theta)")
            ax[i, 2].axvline(45, color="grey", ls=":"); ax[i, 2].axvline(135, color="grey", ls=":")
            ax[i, 2].set_title("mirror theta_sim -> 90 - theta_sim", fontsize=9); ax[i, 2].legend(fontsize=7)
            H = harmonics(th, y, 20)
            ax[i, 3].bar(list(H), [H[m][0] for m in H], width=1.2)
            ax[i, 3].set_yscale("log"); ax[i, 3].set_xlabel("m"); ax[i, 3].set_title("|A_m| (%)", fontsize=9)
            for a in ax[i, :3]:
                a.set_xlim(0, 360); a.set_xticks(range(0, 361, 45)); a.grid(alpha=0.3); a.set_xlabel("theta_sim (deg)")
        fig.suptitle("Investigation 9: ripple anatomy (Hall-free AMR_xx, theta_exp = theta_sim - 90)")
        fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv9_ripple_anatomy.pdf")); plt.close(fig)

    # ---------------------------------------------------------------------------------------------- robustness
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for key, lab, st in ((("eta0.01_h50", LM), f"eta 0.010, L {LM}", "C0-"), (("grid_tperp0.065_V0.07_h50", LM), f"eta 0.015, L {LM}", "k-"),
                         (("eta0.02_h50", LM), f"eta 0.020, L {LM}", "C1-"), (("full_h50", LC), f"eta 0.015, L {LC}", "C3--")):
        if key in tasks:
            th = tasks[key]["th"]; y = curve(tasks[key], 0)
            ax[0].plot(th, y, st, lw=1.3, label=f"{lab}: {fmt_max(maxima_half(th, y))}")
    for key, lab, st in ((("full_h40", LM), f"L {LM}", "k-"), (("full_h40", LC), f"L {LC}", "C3--")):
        if key in tasks:
            th = tasks[key]["th"]; y = curve(tasks[key], 0)
            ax[1].plot(th, y, st, lw=1.3, label=f"{lab}: {fmt_max(maxima_half(th, y))}")
    for a, h in zip(ax, (50, 40)):
        a.set_title(f"h = {h} T, phi = 0"); a.grid(alpha=0.3); a.set_xlim(0, 360)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
        a.set_xticks(range(0, 361, 45)); a.set_xlabel("theta_sim (deg)"); a.set_ylabel("AMR (%)")
    fig.suptitle("Investigation 9: are the ripples robust to broadening and cluster size?")
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv9_robustness.pdf")); plt.close(fig)

    # ---------------------------------------------------------------------------------------------- coupling grid
    tps = sorted({t["md"]["t_perp"] for (n, L), t in tasks.items() if n.startswith("grid_")})
    vs = sorted({t["md"]["V_CoTa"] for (n, L), t in tasks.items() if n.startswith("grid_")})
    if tps and vs:
        fig, ax = plt.subplots(len(tps), len(vs), figsize=(5.2 * len(vs), 3.4 * len(tps)), squeeze=False, sharex=True)
        for (n, L), t in tasks.items():
            if not n.startswith("grid_"):
                continue
            i, j = tps.index(t["md"]["t_perp"]), vs.index(t["md"]["V_CoTa"])
            th = t["th"]; y = curve(t, 0)
            ax[i, j].plot(th, y, "k-", lw=1.3)
            for p, v in maxima_half(th, y):
                ax[i, j].plot([p, p + 180], [v, v], "rv", ms=5)
            ax[i, j].set_title(f"t_perp {t['md']['t_perp']:g}, V {t['md']['V_CoTa']:g}: {fmt_max(maxima_half(th, y))}"
                               f" | m<={truncation_order(th, y)}", fontsize=8)
            ax[i, j].grid(alpha=0.3); ax[i, j].set_xticks(range(0, 361, 45))
        fig.suptitle("Investigation 9: AMR_xx at phi = 0, h = 50 T, t_perp (rows) x V_CoTa (columns); dressed Co level fixed")
        fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv9_coupling_grid.pdf")); plt.close(fig)

    # ---------------------------------------------------------------------------------------------- projection
    proj = [("grid_tperp0.065_V0.07_h50", "full, h 50"), ("proj_Taz_Coz_h50", "Ta z / Co z, h 50"),
            ("proj_Taz_Cofull_h50", "Ta z / Co full, h 50"), ("proj_Taxy_Cofull_h50", "Ta xy / Co full, h 50"),
            ("full_h40", "full, h 40"), ("proj_Taz_Coz_h40", "Ta z / Co z, h 40")]
    proj = [(n, lab) for n, lab in proj if (n, LM) in tasks]
    if proj:
        fig, ax = plt.subplots(len(proj), 2, figsize=(13, 2.8 * len(proj)), squeeze=False, sharex=True)
        for i, (n, lab) in enumerate(proj):
            t = tasks[(n, LM)]; th = t["th"]
            for j, phi in enumerate((0, 90)):
                y = curve(t, phi); y90, y180 = period_split(th, y)
                ax[i, j].plot(th, y, "k-", lw=1.2, label="AMR")
                ax[i, j].plot(th, y180, "C3", lw=0.9, label="period-180-only part")
                dev = np.ptp(y180) / max(np.ptp(y), 1e-30)
                ax[i, j].set_title(f"{lab}, phi = {phi}: p-t-p {np.ptp(y):.1f} %, period-180 part / total = {dev:.1e}", fontsize=8)
                ax[i, j].grid(alpha=0.3); ax[i, j].set_xticks(range(0, 361, 45))
        ax[0, 0].legend(fontsize=7)
        fig.suptitle("Investigation 9: exchange projections (z / z must repeat every 90 deg)")
        fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv9_projection.pdf")); plt.close(fig)

    # ---------------------------------------------------------------------------------------------- torque analogue
    avail = [(h, t) for h, t in full.items() if t is not None and "omega_T0" in t["arr"]]
    if avail:
        fig, ax = plt.subplots(len(avail), 2, figsize=(13, 3.8 * len(avail)), squeeze=False)
        for i, (h, t) in enumerate(avail):
            th = t["th"]; om = t["arr"]["omega_T0"]
            tq = torque(th, om); tqa = domain_average(th, tq)
            ax[i, 0].plot(th, 1e3 * (om - om.mean()), "k-", label="single domain")
            ax[i, 0].plot(th, 1e3 * (domain_average(th, om) - om.mean()), "C2-", label="3-domain average")
            ax[i, 0].set_ylabel("omega - <omega> (meV / supercell)")
            ms, msa = maxima(th, tq, 0.02), maxima(th, tqa, 0.02)
            ax[i, 1].plot(th, tq, "k-", label=f"single: maxima {[round(p) for p, _ in ms]}")
            ax[i, 1].plot(th, tqa, "C2-", label=f"3 domains: spacings {spacings([p for p, _ in msa])}")
            ax[i, 1].set_ylabel("-d omega / d theta (eV / rad)")
            for a in ax[i]:
                a.set_title(f"h = {h} T", fontsize=9); a.legend(fontsize=7); a.grid(alpha=0.3)
                a.set_xlim(0, 360); a.set_xticks(range(0, 361, 45)); a.set_xlabel("theta_sim (deg)")
        fig.suptitle("Investigation 9: grand potential and torque analogue (6 evenly spaced peaks expected from a C6-averaged scalar)")
        fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "Inv9_torque.pdf")); plt.close(fig)

    print(f"Saved investigation 9 plots and summary to {plot_dir}")


if __name__ == "__main__":
    main()
