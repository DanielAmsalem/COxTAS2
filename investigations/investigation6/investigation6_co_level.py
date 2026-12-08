# -*- coding: utf-8 -*-
"""
Dressed Co level: re-tune mu_Co so that the Co gamma band keeps its V_CoTa = 0 filling.

Why (Job 5 analysis, 2026-12-07): the Co-Ta hybridization V_CoTa pushes the Co level UP by
second-order level repulsion from the mostly filled Ta band,
    eps_Co(dressed) ~ eps_Co(bare) + kappa * V_CoTa**2,   kappa ~ 2.4 eV^-1 (band centre),
                                                            ~ 3 eV^-1 (band bottom near E_F).
The gamma pockets are shallow (their band bottom sits ~10-25 meV below E_F), so even V = 0.07 eV
(a ~15 meV shift) cuts the Co filling from 0.34 to 0.13 per Co site and the circles in the
Star-of-David triangles disappear. mu_Co (2.545 t_Co) was fitted at V = 0, i.e. it fixes the
DRESSED level. With V != 0 it must be re-fitted, otherwise V and the Co level are confounded.

Criterion: the Co filling at h = 0 (pristine broken_3Q) equals its value at V = V_ref (default 0)
with the canonical mu_Co. n_Co grows monotonically with mu_Co (the on-site energy is -mu_Co), so a
bracketed bisection converges; finite-size level crossings make n_Co step in ~0.002 increments
at L = 30, hence the tolerance.

Not called by any job. It documents how MU_CO_DRESSED = -0.0957 eV (canonical_params.py, Job 6) was
found: the Co filling at h = 0 for V = 0.07 equals its V = 0 value (0.337 vs 0.340 e per Co at L = 30).
To redo it, pass a function that builds the h = 0 Hamiltonian, e.g. investigation5_Vscan_ARPES.build_hamiltonian.
"""
import numpy as np
from scipy.linalg import eigh


def co_filling(H, co_rows, n_co_sites):
    """Co electrons per Co site (both spins) in the T = 0 ground state of the dense Hamiltonian H."""
    evals, evecs = eigh(H)
    occ = evals < 0.0
    w = np.sum(np.abs(evecs[co_rows][:, occ]) ** 2)
    return float(w / n_co_sites)


def calibrate_mu_co(h_of_params, params, co_rows, n_co_sites, v_ref=0.0, kappa_guess=3.0,
                    tol_n=0.004, tol_mu=1e-4, max_iter=14, log=print):
    """Return (mu_Co, info) such that n_Co(V, mu_Co) = n_Co(v_ref, canonical mu_Co) at h = 0.

    h_of_params(P) -> dense H at h = 0 for parameter dict P (the job's own Hamiltonian builder).
    params: the task's active parameters (canonical mu_Co, task V_CoTa).
    """
    mu0 = float(params["mu_Co"])
    V = float(params["V_CoTa"])
    n_ref = co_filling(h_of_params(dict(params, V_CoTa=v_ref)), co_rows, n_co_sites)
    info = {"V_ref": v_ref, "mu_Co_canonical": mu0, "n_Co_target": n_ref, "steps": []}
    log(f"[co_level] target n_Co = {n_ref:.4f} (V_ref = {v_ref}, mu_Co = {mu0:.6f})")
    if abs(V - v_ref) < 1e-12:
        info.update(mu_Co=mu0, n_Co=n_ref, shift=0.0)
        return mu0, info

    def n_of(mu):
        n = co_filling(h_of_params(dict(params, mu_Co=mu)), co_rows, n_co_sites)
        info["steps"].append((float(mu), float(n)))
        log(f"[co_level] mu_Co = {mu:+.6f} (shift {1e3 * (mu - mu0):+.2f} meV) -> n_Co = {n:.4f}")
        return n

    # bracket: lo below target, hi above target (n_Co increases with mu_Co)
    lo, n_lo = mu0, n_of(mu0)
    step = max(kappa_guess * (V ** 2 - v_ref ** 2), 2e-3)
    hi = mu0 + step
    n_hi = n_of(hi)
    while n_hi < n_ref and len(info["steps"]) < max_iter:
        lo, n_lo = hi, n_hi
        step *= 2.0
        hi = mu0 + step
        n_hi = n_of(hi)
    if n_lo > n_ref:  # V < v_ref or unusual sign: search downwards
        hi, n_hi = lo, n_lo
        lo = mu0 - step
        n_lo = n_of(lo)

    best = min([(abs(n_lo - n_ref), lo, n_lo), (abs(n_hi - n_ref), hi, n_hi)])
    while len(info["steps"]) < max_iter and best[0] > tol_n and (hi - lo) > tol_mu:
        # secant guess inside the bracket, safeguarded towards the middle
        if n_hi != n_lo:
            mid = lo + (n_ref - n_lo) * (hi - lo) / (n_hi - n_lo)
            mid = min(max(mid, lo + 0.1 * (hi - lo)), hi - 0.1 * (hi - lo))
        else:
            mid = 0.5 * (lo + hi)
        n_mid = n_of(mid)
        if n_mid < n_ref:
            lo, n_lo = mid, n_mid
        else:
            hi, n_hi = mid, n_mid
        best = min(best, (abs(n_mid - n_ref), mid, n_mid))

    _, mu_best, n_best = best
    info.update(mu_Co=float(mu_best), n_Co=float(n_best), shift=float(mu_best - mu0))
    log(f"[co_level] V_CoTa = {V}: mu_Co = {mu_best:+.6f} (shift {1e3 * (mu_best - mu0):+.2f} meV), "
        f"n_Co = {n_best:.4f} vs target {n_ref:.4f}")
    return float(mu_best), info
