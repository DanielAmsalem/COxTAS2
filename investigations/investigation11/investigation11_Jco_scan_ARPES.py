# -*- coding: utf-8 -*-
import os
import sys
import datetime
import concurrent.futures

"""
INVESTIGATION 11 (ARPES): HOW THE Co EXCHANGE J_Co SHAPES THE FERMI SURFACE AND THE DOUBLE vHs
The canonical Hamiltonian (investigation 6 model: t_perp = 0.065, V_CoTa = 0.07, mu_Co = MU_CO_DRESSED = -0.0957 eV,
J_CoTa = 0.28 eV kept fixed) with only J_Co changed:
    J_Co / |t_Co| = 0, 1, 2, 4, 7, 10, 15   (|t_Co| = 0.0434 eV, so J_Co = 0 ... 0.651 eV)
    plus the canonical J_Co = 0.028 eV (= 0.645 |t_Co|) as the reference column.
For every J_Co, three Co textures at zero field (no canting, no Zeeman), defined exactly as in
KMKtag_AND_ARPES_hightenedkondo.py (Co superlattice coordinates m1 = (2 n1 + n2) / 3, m2 = (n2 - n1) / 3):
    3Q      broken (2 up / 2 down) tetrahedral 3Q: S = ((-1)^m1, (-1)^m2, (-1)^(m1+m2)) / sqrt(3)
    1Q      collinear stripe: S = (0, 0, (-1)^m1)
    2Q_120  in-plane 120-degree order: angle = (2 pi / 3)(2 m1 + m2)   (labelled "2Q (120 deg)" in the reference figure)
Saved per (J_Co, texture): A(k, E_F) on a 400 x 400 grid (as the reference summary), the Co-only map, the three
K_co - M_co - K'_co cuts (0, 60, 120 deg) on E = -1 ... +1 eV (2 meV steps; the summary zooms to +/-0.3 eV) for the
full photoemission weight (Ta A 1.0, Ta B 0.1, Co 0.5) and for the Co rows alone (used to locate the gamma band
and its double vHs), S_z of the cuts, and the Co filling.
8 tasks (one per J_Co) * 4 CPUs (3 textures in parallel). Memory: 3 workers x ~1.5 GB of the 32 GB requested.
Output: /home/amsalda/Co3rd_Ta_S2/investigation11_Jco_scan_ARPES_results_<TAG>_muCo0.0957/Inv11_<J>/ARPES_<J>_<texture>.npz
Plot with investigation11_plot.py.
"""

# --- Setup SLURM Thread Allocation BEFORE NUMPY ---
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.linalg import eigh
from pathlib import Path
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)  # canonical_params.py lives in the repository root
from canonical_params import T_PERP, V_COTA, TAG, MU_CO_DRESSED  # canonical t_perp / V_CoTa (canonical_params.py)

total_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
num_workers = min(max(int(total_cpus - 1), 1), 3)
print(f"Worker number set to {num_workers} ; for {total_cpus} CPUs", flush=True)

# --- Global Lattice Parameters (Identical to Job 1 & ARPES script) ---
L = int(os.environ.get("COXTAS_L", 30))   # COXTAS_L only for quick local tests
N_cells = L * L
N_Ta_sites = 2 * N_cells
N_Co_sites = N_cells // 3
N_sites = N_Ta_sites + N_Co_sites
N_states = 2 * N_sites

a = 1.0
a1 = np.array([a, 0.0])
a2 = np.array([0.5 * a, np.sqrt(3.0) * a / 2.0])

d_Ta_A = np.array([0.0, 0.0])
d_Ta_B = np.array([0.5 * a, a / (2.0 * np.sqrt(3.0))])
d_Co = np.array([0.0, a / np.sqrt(3.0)])

# --- Baseline Electronic Constants (Identical to Job 1) ---
BASE_PARAMS = {
    "t_Ta_intra": 0.7,
    "t2_Ta_intra": 0.05 * 0.7,     # 0.035 eV
    "t3_Ta_intra": 0.15 * 0.7,     # 0.105 eV
    "t_Ta_inter": T_PERP,          # canonical bare Ta-Ta hopping (canonical_params.py; 0.065 eV)
    "lambda_soc": 0.2,
    "mu_Ta": 2.5 * 0.7,            # 1.75 eV
    "t_Co": -0.062 * 0.7,          # -0.0434 eV
    "J_Co": 0.04 * 0.7,            # 0.028 eV
    "mu_Co": 2.545 * (-0.062 * 0.7),
    "V_CoTa": V_COTA,              # canonical Co-Ta hybridization (canonical_params.py; 0.07 eV, chosen 2026-12-07)
    "J_CoTa": 10.0 * (0.04 * 0.7), # 0.280 eV
}

# --- Investigation 11: J_Co scan in units of |t_Co| (J_CoTa stays at its canonical 0.28 eV) ---
J_UNIT = abs(BASE_PARAMS["t_Co"])                 # 0.0434 eV
J_OVER_TCO = [0.0, 1.0, 2.0, 4.0, 7.0, 10.0, 15.0]
ABLATION_LIST = [(f"Jco{r:g}tCo", {"mu_Co": MU_CO_DRESSED, "J_Co": r * J_UNIT}) for r in J_OVER_TCO]
ABLATION_LIST.append(("Jco_canonical", {"mu_Co": MU_CO_DRESSED}))   # J_Co = 0.028 eV = 0.645 |t_Co| (reference)
# 8 tasks, #SBATCH --array=1-8

# --- Field Snapshots (Fixed chi = 100.0, h = 40.0 T + h = 0 T Reference) ---
chi_val = 100.0
tes_to_ev = 0.00011576  # g * mu_B = 2.0 * 5.788e-5 eV/T
clockwise_sample_rotation = True

SNAPSHOTS = [   # (texture, h, theta): zero field, no canting, no Zeeman
    ("3Q",     0.0, 0.0),
    ("1Q",     0.0, 0.0),
    ("2Q_120", 0.0, 0.0),
]

# --- ARPES Resolution Parameters ---
eta = 0.015
k_res_2D = 400
k_res_1D = 300
E_res = 1001
E_vals = np.linspace(-1.0, 1.0, E_res)   # 2 meV steps; the summary zooms to +/-0.3 eV

# --- Map SLURM_ARRAY_TASK_ID (1..9) to Ablation Variant ---
task_id_str = os.environ.get("SLURM_ARRAY_TASK_ID", "1")
try:
    task_id = int(task_id_str)
except ValueError:
    task_id = 1

if task_id < 1 or task_id > len(ABLATION_LIST):
    print(f"SLURM_ARRAY_TASK_ID={task_id} out of range [1, {len(ABLATION_LIST)}]. Exiting.", flush=True)
    sys.exit(0)

assigned_variant, assigned_overrides = ABLATION_LIST[task_id - 1]
ACTIVE_PARAMS = dict(BASE_PARAMS)
ACTIVE_PARAMS.update(assigned_overrides)

out_root = Path(f"/home/amsalda/Co3rd_Ta_S2/investigation11_Jco_scan_ARPES_results_{TAG}_muCo{abs(MU_CO_DRESSED):g}")
out_dir = out_root / f"Inv11_{assigned_variant}"
out_dir.mkdir(parents=True, exist_ok=True)
run_name_0 = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

print(
    f"Investigation 11 Task {task_id}/{len(ABLATION_LIST)}: {assigned_variant} | J_Co = {ACTIVE_PARAMS['J_Co']:.4f} eV "
    f"(J_Co/|t_Co| = {ACTIVE_PARAMS['J_Co'] / J_UNIT:.3f}) | J_CoTa = {ACTIVE_PARAMS['J_CoTa']} | textures={[s[0] for s in SNAPSHOTS]}",
    flush=True
)

# =============================================================================
# COBALT SUPERLATTICE RECIPROCAL BASIS & 0 / 60 / 120 DEG PATHS
# =============================================================================
a_co1 = a1 + a2
a_co2 = -a1 + 2.0 * a2
A_co = np.array([a_co1, a_co2])
B_co = 2.0 * np.pi * np.linalg.inv(A_co).T
b_co1 = B_co[0, :]
b_co2 = B_co[1, :]

K_pt = (2.0 * b_co1 + b_co2) / 3.0
M_pt = (b_co1 + b_co2) / 2.0
K_prime_pt = (b_co1 + 2.0 * b_co2) / 3.0


def rotate_cw(v, deg):
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, s], [-s, c]]).dot(v)


def make_kmk_path(rot_deg):
    k1 = rotate_cw(K_pt, rot_deg)
    m = rotate_cw(M_pt, rot_deg)
    k2 = rotate_cw(K_prime_pt, rot_deg)
    n_half = k_res_1D // 2
    kx = np.concatenate([np.linspace(k1[0], m[0], n_half, endpoint=False),
                         np.linspace(m[0], k2[0], k_res_1D - n_half)])
    ky = np.concatenate([np.linspace(k1[1], m[1], n_half, endpoint=False),
                         np.linspace(m[1], k2[1], k_res_1D - n_half)])
    return kx, ky, k1, m, k2


k_path_x_0, k_path_y_0, _, M_pt_0, _ = make_kmk_path(0.0)
k_path_x_60, k_path_y_60, _, M_pt_60, _ = make_kmk_path(60.0)
k_path_x_120, k_path_y_120, _, M_pt_120, _ = make_kmk_path(120.0)

k_dist = np.zeros(k_res_1D)
for i in range(1, k_res_1D):
    k_dist[i] = k_dist[i - 1] + np.hypot(
        k_path_x_0[i] - k_path_x_0[i - 1], k_path_y_0[i] - k_path_y_0[i - 1]
    )

kx_vals = np.linspace(-5.0, 5.0, k_res_2D)
ky_vals = np.linspace(-5.0, 5.0, k_res_2D)
KX, KY = np.meshgrid(kx_vals, ky_vals)
KX_flat, KY_flat = KX.flatten(), KY.flatten()

# --- Real-Space Site Coordinates, Superlattice Map & Photoelectron Escape Factors ---
co_idx_map = {}
co_counter = 0
for n1 in range(L):
    for n2 in range(L):
        if (n1 - n2) % 3 == 0:
            co_idx_map[(n1, n2)] = co_counter
            co_counter += 1


def get_ta_index(n1, n2, sub):
    return ((n1 % L) * L + (n2 % L)) * 2 + sub


def get_co_index(n1, n2):
    return N_Ta_sites + co_idx_map[(n1 % L, n2 % L)]


R_x = np.zeros(N_sites, dtype=float)
R_y = np.zeros(N_sites, dtype=float)
for n1 in range(L):
    for n2 in range(L):
        i_A = get_ta_index(n1, n2, 0)
        i_B = get_ta_index(n1, n2, 1)
        pos_A = n1 * a1 + n2 * a2 + d_Ta_A
        pos_B = n1 * a1 + n2 * a2 + d_Ta_B
        R_x[i_A], R_y[i_A] = pos_A[0], pos_A[1]
        R_x[i_B], R_y[i_B] = pos_B[0], pos_B[1]
        if (n1 - n2) % 3 == 0:
            i_Co = get_co_index(n1, n2)
            pos_Co = n1 * a1 + n2 * a2 + d_Co
            R_x[i_Co], R_y[i_Co] = pos_Co[0], pos_Co[1]

# Identical surface sensitivity weighting to KMKtag_AND_ARPES_hightenedkondo.py
ESCAPE_FACTOR = np.empty(N_sites, dtype=float)
ESCAPE_FACTOR[0:N_Ta_sites:2] = 1.0  # Top Ta Layer A
ESCAPE_FACTOR[1:N_Ta_sites:2] = 0.1  # Bottom Ta Layer B
ESCAPE_FACTOR[N_Ta_sites:] = 0.5     # Intercalated Co Layer

# Pre-compute 1D Fourier projection phase matrices once (shape: 300 x 2100 each)
PHASE_1D = {
    "0":   np.exp(-1j * (k_path_x_0[:, None] * R_x[None, :] + k_path_y_0[:, None] * R_y[None, :])),
    "60":  np.exp(-1j * (k_path_x_60[:, None] * R_x[None, :] + k_path_y_60[:, None] * R_y[None, :])),
    "120": np.exp(-1j * (k_path_x_120[:, None] * R_x[None, :] + k_path_y_120[:, None] * R_y[None, :])),
}


# =============================================================================
# BROKEN_3Q SPINS, CANTING & HAMILTONIAN WITH ELECTRONIC ZEEMAN
# =============================================================================

def generate_pristine_broken_3Q():
    spins = np.zeros((N_Co_sites, 3), dtype=float)
    for n1 in range(L):
        for n2 in range(L):
            if (n1 - n2) % 3 == 0:
                idx = co_idx_map[(n1, n2)]
                x = (2 * n1 + n2) // 3
                y = (-n1 + n2) // 3
                spins[idx] = [
                    ((-1) ** x) / np.sqrt(3.0),
                    ((-1) ** y) / np.sqrt(3.0),
                    ((-1) ** (x + y)) / np.sqrt(3.0),
                ]
    return spins


def cant_spins_to_theta(base_spins, theta_rad, chi_v, h_mag):
    if h_mag == 0.0:
        return base_spins.copy()
    theta_eff = -theta_rad if clockwise_sample_rotation else theta_rad
    h_hat = np.array([np.cos(theta_eff), np.sin(theta_eff), 0.0])
    proj = np.dot(base_spins, chi_v * h_mag * h_hat)
    S_ = base_spins + proj[:, np.newaxis] * h_hat[np.newaxis, :]
    norms = np.linalg.norm(S_, axis=1, keepdims=True)
    return S_ / np.where(norms == 0, 1.0, norms)


BASE_SPINS = generate_pristine_broken_3Q()


def generate_texture(kind):
    """Zero-field Co textures, exactly as in KMKtag_AND_ARPES_hightenedkondo.py (normalized)."""
    spins = np.zeros((N_Co_sites, 3), dtype=float)
    for n1 in range(L):
        for n2 in range(L):
            if (n1 - n2) % 3 == 0:
                idx = co_idx_map[(n1, n2)]
                m1 = (2 * n1 + n2) // 3
                m2 = (n2 - n1) // 3
                if kind == "3Q":
                    s = [(-1) ** m1, (-1) ** m2, (-1) ** (m1 + m2)]
                elif kind == "1Q":
                    s = [0.0, 0.0, (-1) ** m1]
                elif kind == "2Q_120":
                    ang = (2.0 * np.pi / 3.0) * (2 * m1 + m2)
                    s = [np.cos(ang), np.sin(ang), 0.0]
                else:
                    raise ValueError(kind)
                s = np.array(s, dtype=float)
                spins[idx] = s / np.linalg.norm(s)
    return spins


TEXTURE_SPINS = {name: generate_texture(name) for name, _, _ in SNAPSHOTS}
assert np.allclose(TEXTURE_SPINS["3Q"], BASE_SPINS)   # same broken 3Q as the transport investigations


def build_hamiltonian(spins, h_mag, theta_rad, P):
    t1 = P["t_Ta_intra"]
    t2 = P["t2_Ta_intra"]
    t3 = P["t3_Ta_intra"]
    t_inter = P["t_Ta_inter"]
    lam_soc = P["lambda_soc"]
    mu_Ta = P["mu_Ta"]
    t_Co = P["t_Co"]
    J_Co = P["J_Co"]
    mu_Co = P["mu_Co"]
    V_CoTa = P["V_CoTa"]
    J_CoTa = P["J_CoTa"]

    H = np.zeros((N_states, N_states), dtype=np.complex128)

    for n1 in range(L):
        for n2 in range(L):
            i_Ta_A = get_ta_index(n1, n2, 0)
            i_Ta_B = get_ta_index(n1, n2, 1)

            H[i_Ta_A, i_Ta_A] += -mu_Ta
            H[i_Ta_B, i_Ta_B] += -mu_Ta
            H[i_Ta_A + N_sites, i_Ta_A + N_sites] += -mu_Ta
            H[i_Ta_B + N_sites, i_Ta_B + N_sites] += -mu_Ta

            if t_inter != 0.0:
                for dn1, dn2 in [(0, 0), (-1, 0), (0, -1)]:
                    nb = get_ta_index(n1 + dn1, n2 + dn2, 1)
                    H[i_Ta_A, nb] += -t_inter
                    H[nb, i_Ta_A] += -t_inter
                    H[i_Ta_A + N_sites, nb + N_sites] += -t_inter
                    H[nb + N_sites, i_Ta_A + N_sites] += -t_inter

            # Ta Layer A
            for (dn1, dn2), sign in [((1, 0), 1), ((0, 1), -1), ((-1, 1), 1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                term_up = -t1 + 1j * sign * lam_soc
                term_down = -t1 - 1j * sign * lam_soc
                H[i_Ta_A, nn] += term_up
                H[nn, i_Ta_A] += np.conj(term_up)
                H[i_Ta_A + N_sites, nn + N_sites] += term_down
                H[nn + N_sites, i_Ta_A + N_sites] += np.conj(term_down)

            if t2 != 0.0:
                for dn1, dn2 in [(1, 1), (-1, 2), (2, -1)]:
                    nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                    H[i_Ta_A, nn] += -t2
                    H[nn, i_Ta_A] += -t2
                    H[i_Ta_A + N_sites, nn + N_sites] += -t2
                    H[nn + N_sites, i_Ta_A + N_sites] += -t2

            if t3 != 0.0:
                for dn1, dn2 in [(2, 0), (0, 2), (-2, 2)]:
                    nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                    H[i_Ta_A, nn] += -t3
                    H[nn, i_Ta_A] += -t3
                    H[i_Ta_A + N_sites, nn + N_sites] += -t3
                    H[nn + N_sites, i_Ta_A + N_sites] += -t3

            # Ta Layer B
            for (dn1, dn2), sign in [((1, 0), -1), ((0, 1), 1), ((-1, 1), -1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                term_up = -t1 + 1j * sign * lam_soc
                term_down = -t1 - 1j * sign * lam_soc
                H[i_Ta_B, nn] += term_up
                H[nn, i_Ta_B] += np.conj(term_up)
                H[i_Ta_B + N_sites, nn + N_sites] += term_down
                H[nn + N_sites, i_Ta_B + N_sites] += np.conj(term_down)

            if t2 != 0.0:
                for dn1, dn2 in [(1, 1), (-1, 2), (2, -1)]:
                    nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                    H[i_Ta_B, nn] += -t2
                    H[nn, i_Ta_B] += -t2
                    H[i_Ta_B + N_sites, nn + N_sites] += -t2
                    H[nn + N_sites, i_Ta_B + N_sites] += -t2

            if t3 != 0.0:
                for dn1, dn2 in [(2, 0), (0, 2), (-2, 2)]:
                    nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                    H[i_Ta_B, nn] += -t3
                    H[nn, i_Ta_B] += -t3
                    H[i_Ta_B + N_sites, nn + N_sites] += -t3
                    H[nn + N_sites, i_Ta_B + N_sites] += -t3

            # Co Superlattice & Exchange
            if (n1 - n2) % 3 == 0:
                i_Co = get_co_index(n1, n2)
                idx_co = co_idx_map[(n1 % L, n2 % L)]
                Sx, Sy, Sz = spins[idx_co]

                if t_Co != 0.0:
                    for dn1, dn2 in [(1, 1), (-1, -1), (-1, 2), (1, -2), (2, -1), (-2, 1)]:
                        nn_Co = get_co_index(n1 + dn1, n2 + dn2)
                        H[i_Co, nn_Co] += -t_Co
                        H[i_Co + N_sites, nn_Co + N_sites] += -t_Co

                co_diag = -mu_Co if (t_Co != 0.0 or V_CoTa != 0.0 or J_Co != 0.0) else 50.0
                H[i_Co, i_Co] += -J_Co * Sz + co_diag
                H[i_Co + N_sites, i_Co + N_sites] += J_Co * Sz + co_diag
                if J_Co != 0.0:
                    H[i_Co, i_Co + N_sites] += -J_Co * (Sx - 1j * Sy)
                    H[i_Co + N_sites, i_Co] += -J_Co * (Sx + 1j * Sy)

                neighbors_Ta = [
                    (0, 0, 0), (-1, 1, 0), (0, 1, 0),
                    (0, 0, 1), (-1, 0, 1), (-1, 1, 1),
                ]
                for dn1, dn2, sub in neighbors_Ta:
                    nn_Ta = get_ta_index(n1 + dn1, n2 + dn2, sub)
                    if V_CoTa != 0.0:
                        H[i_Co, nn_Ta] += -V_CoTa
                        H[nn_Ta, i_Co] += -V_CoTa
                        H[i_Co + N_sites, nn_Ta + N_sites] += -V_CoTa
                        H[nn_Ta + N_sites, i_Co + N_sites] += -V_CoTa
                    if J_CoTa != 0.0:
                        H[nn_Ta, nn_Ta] += -J_CoTa * Sz
                        H[nn_Ta + N_sites, nn_Ta + N_sites] += J_CoTa * Sz
                        H[nn_Ta, nn_Ta + N_sites] += -J_CoTa * (Sx - 1j * Sy)
                        H[nn_Ta + N_sites, nn_Ta] += -J_CoTa * (Sx + 1j * Sy)

    # --- Bare Electronic In-Plane Zeeman Term: +0.5 * (g * mu_B * B) * (h_hat . sigma) ---
    if h_mag != 0.0:
        theta_eff = -theta_rad if clockwise_sample_rotation else theta_rad
        zeeman_amp = 0.5 * h_mag  # mu_B * B_tesla
        Bx = zeeman_amp * np.cos(theta_eff)
        By = zeeman_amp * np.sin(theta_eff)
        idx_all = np.arange(N_sites)
        H[idx_all, idx_all + N_sites] += Bx - 1j * By
        H[idx_all + N_sites, idx_all] += Bx + 1j * By

    return H


# =============================================================================
# VECTORIZED BLAS SPIN-ARPES COMPUTATION (A, Sx, Sy, Sz)
# =============================================================================

def compute_snapshot(snap_tag, h_tesla, theta_deg):
    theta_rad = np.deg2rad(theta_deg)
    h_mag = h_tesla * tes_to_ev
    theta_eff = -theta_rad if clockwise_sample_rotation else theta_rad
    print(f"[Start] {assigned_variant} | {snap_tag} (h={h_tesla}T, theta={theta_deg} deg)", flush=True)

    spins = TEXTURE_SPINS[snap_tag]   # zero field: the texture itself, no canting
    H = build_hamiltonian(spins, h_mag, theta_rad, ACTIVE_PARAMS)
    evals, evecs = eigh(H)
    del H

    # --- PART A: 2D Fermi Surface (E = 0) via Chunked BLAS Matmul ---
    valid_2d = np.where(np.abs(evals) < 5.0 * eta)[0]
    if len(valid_2d) == 0:
        valid_2d = np.argsort(np.abs(evals))[:40]

    L_2d = (eta / np.pi) / (evals[valid_2d] ** 2 + eta ** 2)
    U_up_2d = evecs[:N_sites, valid_2d] * ESCAPE_FACTOR[:, None]
    U_dn_2d = evecs[N_sites:, valid_2d] * ESCAPE_FACTOR[:, None]

    n_k2d = len(KX_flat)
    A_flat = np.zeros(n_k2d, dtype=float)
    Sx_flat = np.zeros(n_k2d, dtype=float)
    Sy_flat = np.zeros(n_k2d, dtype=float)
    Sz_flat = np.zeros(n_k2d, dtype=float)

    chunk_k = 3000
    for i0 in range(0, n_k2d, chunk_k):
        i1 = min(i0 + chunk_k, n_k2d)
        phase = np.exp(-1j * (KX_flat[i0:i1, None] * R_x[None, :] + KY_flat[i0:i1, None] * R_y[None, :]))
        psi_up = phase @ U_up_2d
        psi_dn = phase @ U_dn_2d

        w_up = np.abs(psi_up) ** 2
        w_dn = np.abs(psi_dn) ** 2
        cross = np.conj(psi_up) * psi_dn

        A_flat[i0:i1] = (w_up + w_dn) @ L_2d
        Sz_flat[i0:i1] = (w_up - w_dn) @ L_2d
        Sx_flat[i0:i1] = (2.0 * np.real(cross)) @ L_2d
        Sy_flat[i0:i1] = (2.0 * np.imag(cross)) @ L_2d

    A_2D = A_flat.reshape(k_res_2D, k_res_2D)
    Sx_2D = Sx_flat.reshape(k_res_2D, k_res_2D)
    Sy_2D = Sy_flat.reshape(k_res_2D, k_res_2D)
    Sz_2D = Sz_flat.reshape(k_res_2D, k_res_2D)

    # --- Co-only A_Co(k, E_F) (Co rows only, escape factor 1) to follow the gamma pockets ---
    co_cols = slice(N_Ta_sites, N_sites)
    Uc_up = evecs[N_Ta_sites:N_sites, valid_2d]
    Uc_dn = evecs[N_sites + N_Ta_sites:, valid_2d]
    A_Co_flat = np.zeros(n_k2d, dtype=float)
    for i0 in range(0, n_k2d, chunk_k):
        i1 = min(i0 + chunk_k, n_k2d)
        phase_co = np.exp(-1j * (KX_flat[i0:i1, None] * R_x[None, co_cols] + KY_flat[i0:i1, None] * R_y[None, co_cols]))
        A_Co_flat[i0:i1] = (np.abs(phase_co @ Uc_up) ** 2 + np.abs(phase_co @ Uc_dn) ** 2) @ L_2d
    A_2D_Co = A_Co_flat.reshape(k_res_2D, k_res_2D)

    # --- PART B: 1D Cuts (0, 60, 120 deg) via BLAS Matmul ---
    valid_1d = np.where((evals >= E_vals[0] - 5.0 * eta) & (evals <= E_vals[-1] + 5.0 * eta))[0]
    if len(valid_1d) == 0:
        valid_1d = np.argsort(np.abs(evals))[:80]

    L_1d = (eta / np.pi) / ((E_vals[None, :] - evals[valid_1d, None]) ** 2 + eta ** 2)  # (M_1d, E_res)
    U_up_1d = evecs[:N_sites, valid_1d] * ESCAPE_FACTOR[:, None]
    U_dn_1d = evecs[N_sites:, valid_1d] * ESCAPE_FACTOR[:, None]

    cuts_out = {}
    for deg_key in ("0", "60", "120"):
        psi_up = PHASE_1D[deg_key] @ U_up_1d
        psi_dn = PHASE_1D[deg_key] @ U_dn_1d
        w_up = np.abs(psi_up) ** 2
        w_dn = np.abs(psi_dn) ** 2
        cross = np.conj(psi_up) * psi_dn

        cuts_out[f"A_{deg_key}"] = ((w_up + w_dn) @ L_1d).astype(np.float32)
        cuts_out[f"Sz_{deg_key}"] = ((w_up - w_dn) @ L_1d).astype(np.float32)
        # Co rows only (no escape factor): locates the gamma band and its double vHs
        ph_co = PHASE_1D[deg_key][:, N_Ta_sites:N_sites]
        a_co = np.abs(ph_co @ evecs[N_Ta_sites:N_sites, valid_1d]) ** 2 + np.abs(ph_co @ evecs[N_sites + N_Ta_sites:, valid_1d]) ** 2
        cuts_out[f"A_Co_{deg_key}"] = (a_co @ L_1d).astype(np.float32)

    occ = evals < 0.0
    n_Co_per_site = float((np.sum(np.abs(evecs[N_Ta_sites:N_sites, occ]) ** 2)
                           + np.sum(np.abs(evecs[N_sites + N_Ta_sites:, occ]) ** 2)) / N_Co_sites)

    # Quick diagnostic summary
    mask_2d = A_2D > (np.max(A_2D) * 0.1)
    px_max = float(np.max(np.abs(Sx_2D[mask_2d] / A_2D[mask_2d]))) if np.any(mask_2d) else 0.0
    py_max = float(np.max(np.abs(Sy_2D[mask_2d] / A_2D[mask_2d]))) if np.any(mask_2d) else 0.0
    pz_max = float(np.max(np.abs(Sz_2D[mask_2d] / A_2D[mask_2d]))) if np.any(mask_2d) else 0.0

    # Save compressed .npz
    npz_path = out_dir / f"ARPES_{assigned_variant}_{snap_tag}.npz"
    save_dict = {
        "variant": assigned_variant,
        "snap_tag": snap_tag,
        "h_tesla": float(h_tesla),
        "theta_deg": float(theta_deg),
        "theta_eff_deg": float(np.rad2deg(theta_eff)),
        "chi": float(chi_val),
        "V_CoTa": float(ACTIVE_PARAMS["V_CoTa"]),
        "mu_Co": float(ACTIVE_PARAMS["mu_Co"]),
        "texture": snap_tag,
        "J_Co": float(ACTIVE_PARAMS["J_Co"]),
        "J_unit_tCo": float(J_UNIT),
        "J_over_tCo": float(ACTIVE_PARAMS["J_Co"] / J_UNIT),
        "J_CoTa": float(ACTIVE_PARAMS["J_CoTa"]),
        "n_Co_per_site": n_Co_per_site,
        "k_half_index": int(k_res_1D // 2),
        "t_Ta_inter": float(ACTIVE_PARAMS["t_Ta_inter"]),
        "eta": float(eta),
        "kx_vals": kx_vals.astype(np.float32),
        "ky_vals": ky_vals.astype(np.float32),
        "k_dist": k_dist.astype(np.float32),
        "E_vals": E_vals.astype(np.float32),
        "k_path_x_0": k_path_x_0.astype(np.float32),
        "k_path_y_0": k_path_y_0.astype(np.float32),
        "k_path_x_60": k_path_x_60.astype(np.float32),
        "k_path_y_60": k_path_y_60.astype(np.float32),
        "k_path_x_120": k_path_x_120.astype(np.float32),
        "k_path_y_120": k_path_y_120.astype(np.float32),
        "A_2D": A_2D.astype(np.float32),
        "A_2D_Co": A_2D_Co.astype(np.float32),
        "Sx_2D": Sx_2D.astype(np.float32),
        "Sy_2D": Sy_2D.astype(np.float32),
        "Sz_2D": Sz_2D.astype(np.float32),
        "co_mean_S": np.mean(spins, axis=0).astype(np.float32),
    }
    save_dict.update(cuts_out)
    np.savez_compressed(npz_path, **save_dict)

    print(
        f"[Done]  {assigned_variant} | {snap_tag} | n_Co = {n_Co_per_site:.3f} | max|Px,Py,Pz|(2D) = "
        f"({px_max:.4f}, {py_max:.4f}, {pz_max:.4f}) -> {npz_path.name}",
        flush=True
    )
    return snap_tag, px_max, py_max, pz_max


if __name__ == "__main__":
    with open(out_dir / "parameters.txt", "w") as f:
        f.write(f"=== Investigation 11 (ARPES): J_Co scan, canonical model, zero field ({assigned_variant}) ===\n")
        f.write(f"Timestamp: {run_name_0}\n")
        f.write(f"chi={chi_val}, eta={eta}, k_res_2D={k_res_2D}, k_res_1D={k_res_1D}, E_res={E_res}\n")
        f.write(f"Zero field: no canting, no Zeeman. J_Co / |t_Co| = {ACTIVE_PARAMS['J_Co'] / J_UNIT:.4f}\n")
        f.write(f"Snapshots: {SNAPSHOTS}\n")
        f.write(f"Overrides: {assigned_overrides}\n")
        for k, v in ACTIVE_PARAMS.items():
            f.write(f"  {k} = {v}\n")

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(compute_snapshot, *snap) for snap in SNAPSHOTS]
        for fut in concurrent.futures.as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                print(f"Worker exception: {exc}", flush=True)

    print(f"\nInvestigation 11 Task {task_id}/{len(ABLATION_LIST)} ({assigned_variant}) complete!", flush=True)
