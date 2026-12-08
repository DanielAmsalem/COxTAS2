# -*- coding: utf-8 -*-
"""
Shared analysis helpers for the zfAMR investigations (9 and later).

Conventions (as in the compute scripts):
  * theta is the simulation angle theta_sim; the experimental frame is theta_exp = theta_sim - 90 deg.
  * Every JSON holds the full conductivity tensor of the current frame phi; the phi = 0 file is the crystal frame,
    so rho for any current direction follows from it.
  * The Fermi-sea sigma_xy^anti jumps at level crossings of the finite cluster (not smooth in the canting); the
    "Hall-free" resistivity drops it. sigma_xx, sigma_yy and sigma_xy^sym are smooth (traces of Lorentzians of H).
  * Harmonics: y(theta) = sum_m A_m cos(m theta - p_m); A_m in the units of y (here AMR in %).
"""
import glob
import json
import os

import numpy as np

THETA_EXP_OFFSET = -90.0


def load_phi_json(folder, phi=0):
    """(metadata, theta_deg on [0, 360) sorted and without the 360 duplicate, dict of per-theta arrays)."""
    files = sorted(glob.glob(os.path.join(folder, f"results_*_phi{phi}.json")))
    if not files:
        return None
    d = json.load(open(files[0]))
    rows = sorted(d["results"], key=lambda r: r["theta_deg"])
    th = np.array([r["theta_deg"] for r in rows])
    keep = th < 360.0 - 1e-6
    th = th[keep]
    rows = [r for r, k in zip(rows, keep) if k]
    keys = ("sigma_xx", "sigma_yy", "sigma_xy_sym", "sigma_xy_anti", "rho_xx", "omega_T0", "n_Co_per_site", "dos_EF")
    arr = {k: np.array([r[k] for r in rows]) for k in keys if k in rows[0]}
    return d["metadata"], th, arr


def rho_phi(arr, phi_deg, hall=True):
    """rho along the current direction phi (deg) from the crystal-frame (phi = 0) conductivities."""
    c, s = np.cos(np.deg2rad(phi_deg)), np.sin(np.deg2rad(phi_deg))
    n = np.array([c, s])
    out = np.empty(len(arr["sigma_xx"]))
    for i in range(len(out)):
        a = arr["sigma_xy_anti"][i] if hall else 0.0
        sig = np.array([[arr["sigma_xx"][i], arr["sigma_xy_sym"][i] + a],
                        [arr["sigma_xy_sym"][i] - a, arr["sigma_yy"][i]]])
        out[i] = n @ np.linalg.inv(sig) @ n
    return out


def amr(y):
    return 100.0 * (y / np.mean(y) - 1.0)


def harmonics(th, y, mmax=16):
    """{m: (A_m, phase_deg)} for even m <= mmax (limited by the grid)."""
    t = np.deg2rad(th)
    out = {}
    for m in range(2, mmax + 1, 2):
        if m >= len(th) / 2:
            break
        z = np.mean(y * np.exp(-1j * m * t))
        out[m] = (2.0 * abs(z), float(np.degrees(np.angle(z))))
    return out


def reconstruct(th, y, mset):
    t = np.deg2rad(th)
    r = np.full_like(y, np.mean(y), dtype=float)
    for m in mset:
        z = np.mean(y * np.exp(-1j * m * t))
        r += 2.0 * np.real(z * np.exp(1j * m * t))
    return r


def maxima(th, y, rel_prom=0.0):
    """Periodic local maxima [(theta, value)], parabolic refinement; optional prominence threshold (fraction of p-t-p)."""
    n = len(y)
    step = th[1] - th[0]
    out = []
    for i in range(n):
        a, b, c = y[i - 1], y[i], y[(i + 1) % n]
        if b > a and b >= c:
            den = a - 2 * b + c
            d = 0.5 * (a - c) / den if den != 0 else 0.0
            if rel_prom > 0:
                # prominence: drop to the lower of the two neighbouring minima
                left = min(y[(i - k) % n] for k in range(1, n // 2))
                right = min(y[(i + k) % n] for k in range(1, n // 2))
                if b - max(left, right) < rel_prom * np.ptp(y):
                    continue
            out.append((float((th[i] + d * step) % 360.0), float(b)))
    return out


def maxima_half(th, y):
    """Maxima in [0, 180) (the curves repeat every 180 deg)."""
    return [m for m in maxima(th, y) if m[0] < 180.0]


def truncation_order(th, y, tol_deg=3.0, mmax=24):
    """Smallest M such that the harmonics m <= M reproduce every maximum of y (same count, positions within tol)."""
    target = maxima_half(th, y)
    for M in range(2, mmax + 1, 2):
        if M >= len(th) / 2:
            break
        r = reconstruct(th, y, range(2, M + 1, 2))
        got = maxima_half(th, r)
        if len(got) == len(target) and all(min(abs((g[0] - t[0] + 90) % 180 - 90) for g in got) < tol_deg for t in target):
            return M
    return None


def shifted(th, y, deg):
    """y(theta - deg) on the same grid (periodic interpolation)."""
    return np.interp((th - deg) % 360.0, np.r_[th, 360.0], np.r_[y, y[0]])


def mirror_split(th, y, axis_deg=45.0):
    """Parts even and odd under theta -> 2 axis - theta. With axis 45 deg (simulation frame) the even part is a
    function of sin(2 theta) only (the M_z coordinate of the canted broken-3Q texture), the odd part is cos(2 theta) x f(sin 2 theta)."""
    ym = np.interp((2 * axis_deg - th) % 360.0, np.r_[th, 360.0], np.r_[y, y[0]])
    return 0.5 * (y + ym), 0.5 * (y - ym)


def period_split(th, y):
    """(period-90 part, period-180-only part). A z-only exchange gives a purely period-90 AMR (investigation 9)."""
    yp = shifted(th, y, -90.0)
    return 0.5 * (y + yp), 0.5 * (y - yp)


def domain_average(th, y):
    """Average of a scalar over the three C3-related broken-3Q domains: y_d(theta) = y(theta - 120 d)."""
    return sum(shifted(th, y, 120.0 * d) for d in range(3)) / 3.0


def torque(th, omega):
    """-d omega / d theta (eV per radian, per supercell), periodic central differences."""
    h = np.deg2rad(th[1] - th[0])
    return -(np.roll(omega, -1) - np.roll(omega, 1)) / (2 * h)


def spacings(positions):
    """Gaps between successive periodic maxima (deg) on [0, 360)."""
    p = sorted(positions)
    if len(p) < 2:
        return []
    return [round((p[(i + 1) % len(p)] - p[i]) % 360.0, 1) for i in range(len(p))]


def to_exp(theta_sim):
    return (theta_sim + THETA_EXP_OFFSET) % 360.0
