# -*- coding: utf-8 -*-
import os
import sys
import datetime
import concurrent.futures
import json

"""
PHASE 2A (POINT 3): DENSE CHI-SWEEP AT T=0 (<= 300 CPU ARCHITECTURE)
- Exploits exact 180-deg spin-canting invariance S(theta + pi) == S(theta):
  computes 45 unique angles on [0, 180) deg (exact 4-deg step) and mirrors
  identically onto [180, 360) deg (2x faster, zero approximation).
- 1 SLURM array task = 1 complete (config_type, chi) run (45 angles / 15 workers = 3 diags/worker).
- Saves full rotated transport tensors (phi = 0..90 deg) PLUS zero-cost microscopic
  diagnostics: total/Ta/Co DOS at E_F, min|E_n|, net magnetization <S>,
  scalar spin chirality chi_sc, and physical canting angles (deg).
- Output directory & JSON schema are 100% compatible with plot_peaks.py and plot_zfAMR.py.
"""

# --- Setup SLURM Worker and Thread Allocation BEFORE NUMPY ---
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.linalg import eigh
from pathlib import Path
from canonical_params import T_PERP, V_COTA, TAG, T_CO, J_CO, MU_CO, MU_CO_PAPER, J_COTA, J_COTA_UNIT, CO_TAG  # canonical t_perp / V_CoTa (canonical_params.py)

total_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 17))
# Hard-cap workers to 15 to stay safely below 60GB RAM (15 * ~3GB = ~45GB)
num_workers = min(max(int(total_cpus - 2), 1), 15)
print(f"Worker number set to {num_workers} ; for {total_cpus} CPUs", flush=True)

# --- Global Lattice Parameters (Identical to main.py) ---
L = 30
N_cells = L * L
N_Ta_sites = 2 * N_cells
N_Co_sites = N_cells // 3
N_sites = N_Ta_sites + N_Co_sites
N_states = 2 * N_sites

a = 1.0
A_sys = N_cells * (np.sqrt(3.0) / 2.0) * a ** 2

# --- Tantalum (TaS2) Parameters ---
t_Ta_intra = 0.7
t2_Ta_intra = 0.05 * t_Ta_intra
t3_Ta_intra = 0.15 * t_Ta_intra
t_Ta_inter = T_PERP  # canonical (canonical_params.py)
lambda_soc = 0.2
mu_Ta = 2.5 * t_Ta_intra

# --- Cobalt (Co) Electronic Parameters ---
t_Co = T_CO  # -0.062 eV (Luo et al., Nat. Commun. 2026, Eq. 1; canonical_params.py)
J_Co = J_CO  # 0.040 eV (idem)
mu_Co = MU_CO  # bare level, dressed-level calibrated (canonical_params.py, Job 6)

# --- Coupling Parameters ---
V_CoTa = V_COTA  # canonical (canonical_params.py; provisional 0.07 = 0.1 * t_Ta_intra until Job 5)

# --- Transport, Field & Sweep Parameters ---
eta_0 = 0.015
tes_to_ev = 0.00011576  # g * mu_B = 2.0 * 5.788e-5 eV/T
clockwise_sample_rotation = True
p_sat = None

assigned_J = 10
assigned_h = 40.0  # Fixed flagship field; canting depends solely on alpha = chi * h_0

# 17 chi values spanning perturbative (chi=1) -> ripple onset -> flagship (chi=100) -> strong canting (chi=175)
chi_vals = [
    1.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0,
    60.0, 70.0, 80.0, 90.0, 100.0, 115.0, 130.0, 150.0, 175.0
]

# Tasks 1..17 = broken_3Q ; Tasks 18..34 = symmetric_3Q
config_types = ["broken_3Q", "symmetric_3Q"]

# Zero extra diagonalization cost to evaluate all 7 current angles
phi_deg_vals = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]

# Exact half-period grid: 45 angles on [0, pi) -> mirrored to 90 uniform 4-deg angles on [0, 2*pi)
num_thetas_half = 45

# --- Build 34-Task Master List: (cfg, chi_val) ---
all_array_tasks = [
    (cfg, chi_val)
    for cfg in config_types
    for chi_val in chi_vals
]

task_id_str = os.environ.get("SLURM_ARRAY_TASK_ID", "1")
try:
    task_id = int(task_id_str)
except ValueError:
    task_id = 1

if task_id < 1 or task_id > len(all_array_tasks):
    print(
        f"SLURM_ARRAY_TASK_ID={task_id} is outside valid range [1, {len(all_array_tasks)}]. Exiting cleanly.",
        flush=True
    )
    sys.exit(0)

assigned_cfg, assigned_chi = all_array_tasks[task_id - 1]
chi_label = f"{int(assigned_chi)}" if float(assigned_chi).is_integer() else f"{assigned_chi}"

# Dedicated parent folder so existing zfAMR_FC_results are never overwritten,
# while subfolder names match plot_peaks.py / plot_zfAMR.py regex verbatim.
base_out_root = Path(f"chi_sweep_results_{TAG}")  # canonical runs
out_dir = base_out_root / f"no_sat_Under90_JointModel_Transport_T0_Canted_{assigned_cfg}_eta{eta_0}_h{assigned_h}"
out_dir.mkdir(parents=True, exist_ok=True)

run_name_0 = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

print(
    f"Assigned Array Task {task_id}/{len(all_array_tasks)}: "
    f"cfg={assigned_cfg} | h={assigned_h}T | chi={chi_label} | J_mult={assigned_J} | "
    f"Unique Half-Period Angles={num_thetas_half} (3 diags/worker on {num_workers} workers)",
    flush=True
)

# --- Lattice Vectors & Superlattice Mapping (Identical to main.py) ---
a1 = np.array([a, 0.0])
a2 = np.array([0.5 * a, np.sqrt(3.0) * a / 2.0])

d_Ta_A = np.array([0.0, 0.0])
d_Ta_B = np.array([0.5 * a, a / (2.0 * np.sqrt(3.0))])
d_Co = np.array([0.0, a / np.sqrt(3.0)])

co_idx_map = {}
co_counter = 0
for n1 in range(L):
    for n2 in range(L):
        if (n1 - n2) % 3 == 0:
            co_idx_map[(n1, n2)] = co_counter
            co_counter += 1

# Pre-build Co up-triangle index list for exact scalar spin chirality calculation
CO_UP_TRIANGLES = []
for (n1, n2), idx0 in co_idx_map.items():
    idx1 = co_idx_map[((n1 + 1) % L, (n2 + 1) % L)]
    idx2 = co_idx_map[((n1 - 1) % L, (n2 + 2) % L)]
    CO_UP_TRIANGLES.append((idx0, idx1, idx2))
CO_UP_TRIANGLES = np.array(CO_UP_TRIANGLES, dtype=int)


def get_ta_index(n1, n2, sub):
    return ((n1 % L) * L + (n2 % L)) * 2 + sub


def get_co_index(n1, n2, co_idx_map):
    return N_Ta_sites + co_idx_map[(n1 % L, n2 % L)]


def add_directed_hop(H_mat, Vx_mat, Vy_mat, i, j, val, dx, dy):
    H_mat[i, j] += val
    Vx_mat[i, j] += 1j * val * dx
    Vy_mat[i, j] += 1j * val * dy


# =============================================================================
# PRISTINE 3Q SPIN GENERATION, CANTING & SPIN INVARIANTS
# =============================================================================

def generate_pristine_3Q_state(L_size, co_idx_map, config_type):
    N_co = (L_size * L_size) // 3
    spins = np.zeros((N_co, 3))

    for n1 in range(L_size):
        for n2 in range(L_size):
            if (n1 - n2) % 3 == 0:
                idx = co_idx_map[(n1, n2)]
                x = (2 * n1 + n2) // 3
                y = (-n1 + n2) // 3

                p1 = (-1) ** x
                p2 = (-1) ** y
                p3 = (-1) ** (x + y)

                if config_type == "broken_3Q":
                    Sx = p1 / np.sqrt(3.0)
                    Sy = p2 / np.sqrt(3.0)
                    Sz = p3 / np.sqrt(3.0)
                elif config_type == "symmetric_3Q":
                    Sx = (np.sqrt(2.0) / 3.0) * (p1 - 0.5 * p2 - 0.5 * p3)
                    Sy = (1.0 / np.sqrt(6.0)) * (p2 - p3)
                    Sz = (p1 + p2 + p3) / 3.0
                else:
                    raise ValueError(f"Unknown config_type: {config_type}")

                spins[idx] = [Sx, Sy, Sz]
    return spins


def cant_spins_to_theta(base_spins, theta, chi_val, h_mag):
    theta_eff = -theta if clockwise_sample_rotation else theta
    h_hat = np.array([np.cos(theta_eff), np.sin(theta_eff), 0.0])
    h_vec = h_mag * h_hat

    proj = np.dot(base_spins, chi_val * h_vec)
    S_ = base_spins + proj[:, np.newaxis] * h_hat[np.newaxis, :]

    norms = np.linalg.norm(S_, axis=1, keepdims=True)
    S_new = S_ / np.where(norms == 0, 1.0, norms)
    return S_new


def compute_spin_diagnostics(base_spins, current_spins):
    mean_S = np.mean(current_spins, axis=0)

    # Physical canting angle relative to pristine 3Q spins
    dots = np.clip(np.sum(base_spins * current_spins, axis=1), -1.0, 1.0)
    angles_deg = np.rad2deg(np.arccos(dots))

    # Mean scalar spin chirality over Co up-triangles: S_i . (S_j x S_k)
    Si = current_spins[CO_UP_TRIANGLES[:, 0]]
    Sj = current_spins[CO_UP_TRIANGLES[:, 1]]
    Sk = current_spins[CO_UP_TRIANGLES[:, 2]]
    chi_sc = float(np.mean(np.sum(Si * np.cross(Sj, Sk), axis=1)))

    return {
        "mean_Sx": float(mean_S[0]),
        "mean_Sy": float(mean_S[1]),
        "mean_Sz": float(mean_S[2]),
        "scalar_chirality": chi_sc,
        "mean_cant_angle_deg": float(np.mean(angles_deg)),
        "max_cant_angle_deg": float(np.max(angles_deg)),
    }


BASE_SPINS = generate_pristine_3Q_state(L, co_idx_map, assigned_cfg)


# =============================================================================
# ELECTRONIC HAMILTONIAN & T=0 KUBO SOLVER (IDENTICAL TO main.py + DOS)
# =============================================================================

def build_electronic_matrices(spins, B_x, B_y, J_CoTa_current, co_idx_map):
    H = np.zeros((N_states, N_states), dtype=np.complex128)
    Vx = np.zeros((N_states, N_states), dtype=np.complex128)
    Vy = np.zeros((N_states, N_states), dtype=np.complex128)

    for n1 in range(L):
        for n2 in range(L):
            i_Ta_A = get_ta_index(n1, n2, 0)
            i_Ta_B = get_ta_index(n1, n2, 1)

            H[i_Ta_A, i_Ta_A] += -mu_Ta
            H[i_Ta_B, i_Ta_B] += -mu_Ta
            H[i_Ta_A + N_sites, i_Ta_A + N_sites] += -mu_Ta
            H[i_Ta_B + N_sites, i_Ta_B + N_sites] += -mu_Ta

            for dn1, dn2 in [(0, 0), (-1, 0), (0, -1)]:
                nb = get_ta_index(n1 + dn1, n2 + dn2, 1)
                dr = dn1 * a1 + dn2 * a2 + d_Ta_B - d_Ta_A
                add_directed_hop(H, Vx, Vy, i_Ta_A, nb, -t_Ta_inter, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nb, i_Ta_A, -t_Ta_inter, -dr[0], -dr[1])
                add_directed_hop(H, Vx, Vy, i_Ta_A + N_sites, nb + N_sites, -t_Ta_inter, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nb + N_sites, i_Ta_A + N_sites, -t_Ta_inter, -dr[0], -dr[1])

            for (dn1, dn2), sign in [((1, 0), 1), ((0, 1), -1), ((-1, 1), 1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                dr = dn1 * a1 + dn2 * a2
                term_up = -t_Ta_intra + 1j * sign * lambda_soc
                term_down = -t_Ta_intra - 1j * sign * lambda_soc
                add_directed_hop(H, Vx, Vy, i_Ta_A, nn, term_up, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn, i_Ta_A, np.conj(term_up), -dr[0], -dr[1])
                add_directed_hop(H, Vx, Vy, i_Ta_A + N_sites, nn + N_sites, term_down, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_A + N_sites, np.conj(term_down), -dr[0], -dr[1])

            for dn1, dn2 in [(1, 1), (-1, 2), (2, -1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                dr = dn1 * a1 + dn2 * a2
                add_directed_hop(H, Vx, Vy, i_Ta_A, nn, -t2_Ta_intra, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn, i_Ta_A, -t2_Ta_intra, -dr[0], -dr[1])
                add_directed_hop(H, Vx, Vy, i_Ta_A + N_sites, nn + N_sites, -t2_Ta_intra, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_A + N_sites, -t2_Ta_intra, -dr[0], -dr[1])

            for dn1, dn2 in [(2, 0), (0, 2), (-2, 2)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                dr = dn1 * a1 + dn2 * a2
                add_directed_hop(H, Vx, Vy, i_Ta_A, nn, -t3_Ta_intra, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn, i_Ta_A, -t3_Ta_intra, -dr[0], -dr[1])
                add_directed_hop(H, Vx, Vy, i_Ta_A + N_sites, nn + N_sites, -t3_Ta_intra, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_A + N_sites, -t3_Ta_intra, -dr[0], -dr[1])

            for (dn1, dn2), sign in [((1, 0), -1), ((0, 1), 1), ((-1, 1), -1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                dr = dn1 * a1 + dn2 * a2
                term_up = -t_Ta_intra + 1j * sign * lambda_soc
                term_down = -t_Ta_intra - 1j * sign * lambda_soc
                add_directed_hop(H, Vx, Vy, i_Ta_B, nn, term_up, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn, i_Ta_B, np.conj(term_up), -dr[0], -dr[1])
                add_directed_hop(H, Vx, Vy, i_Ta_B + N_sites, nn + N_sites, term_down, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_B + N_sites, np.conj(term_down), -dr[0], -dr[1])

            for dn1, dn2 in [(1, 1), (-1, 2), (2, -1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                dr = dn1 * a1 + dn2 * a2
                add_directed_hop(H, Vx, Vy, i_Ta_B, nn, -t2_Ta_intra, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn, i_Ta_B, -t2_Ta_intra, -dr[0], -dr[1])
                add_directed_hop(H, Vx, Vy, i_Ta_B + N_sites, nn + N_sites, -t2_Ta_intra, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_B + N_sites, -t2_Ta_intra, -dr[0], -dr[1])

            for dn1, dn2 in [(2, 0), (0, 2), (-2, 2)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                dr = dn1 * a1 + dn2 * a2
                add_directed_hop(H, Vx, Vy, i_Ta_B, nn, -t3_Ta_intra, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn, i_Ta_B, -t3_Ta_intra, -dr[0], -dr[1])
                add_directed_hop(H, Vx, Vy, i_Ta_B + N_sites, nn + N_sites, -t3_Ta_intra, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_B + N_sites, -t3_Ta_intra, -dr[0], -dr[1])

            if (n1 - n2) % 3 == 0:
                i_Co = get_co_index(n1, n2, co_idx_map)
                i_co_mc = co_idx_map[(n1 % L, n2 % L)]

                neighbors_Co = [(1, 1), (-1, -1), (-1, 2), (1, -2), (2, -1), (-2, 1)]
                for dn1, dn2 in neighbors_Co:
                    nn_Co = get_co_index(n1 + dn1, n2 + dn2, co_idx_map)
                    dr = dn1 * a1 + dn2 * a2
                    add_directed_hop(H, Vx, Vy, i_Co, nn_Co, -t_Co, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, i_Co + N_sites, nn_Co + N_sites, -t_Co, dr[0], dr[1])

                Sx, Sy, Sz = spins[i_co_mc]

                H[i_Co, i_Co] += -J_Co * Sz - mu_Co
                H[i_Co + N_sites, i_Co + N_sites] += J_Co * Sz - mu_Co
                H[i_Co, i_Co + N_sites] += -J_Co * (Sx - 1j * Sy)
                H[i_Co + N_sites, i_Co] += -J_Co * (Sx + 1j * Sy)

                neighbors_Ta_Co = [(0, 0, 0), (-1, 1, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 1), (-1, 1, 1)]
                for dn1, dn2, sub in neighbors_Ta_Co:
                    nn_Ta = get_ta_index(n1 + dn1, n2 + dn2, sub)
                    d_sub = d_Ta_A if sub == 0 else d_Ta_B
                    dr = dn1 * a1 + dn2 * a2 + d_sub - d_Co

                    add_directed_hop(H, Vx, Vy, i_Co, nn_Ta, -V_CoTa, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn_Ta, i_Co, -V_CoTa, -dr[0], -dr[1])
                    add_directed_hop(H, Vx, Vy, i_Co + N_sites, nn_Ta + N_sites, -V_CoTa, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn_Ta + N_sites, i_Co + N_sites, -V_CoTa, -dr[0], -dr[1])

                    H[nn_Ta, nn_Ta] += -J_CoTa_current * Sz
                    H[nn_Ta + N_sites, nn_Ta + N_sites] += J_CoTa_current * Sz
                    H[nn_Ta, nn_Ta + N_sites] += -J_CoTa_current * (Sx - 1j * Sy)
                    H[nn_Ta + N_sites, nn_Ta] += -J_CoTa_current * (Sx + 1j * Sy)

    return H, Vx, Vy


def compute_kubo_and_dos_zero_T(evals, evecs, Vx, Vy, eta, A_sys):
    Vx_eig = evecs.conj().T @ Vx @ evecs
    Vy_eig = evecs.conj().T @ Vy @ evecs

    occ = evals < 0.0
    unocc = evals >= 0.0

    E_occ = evals[occ]
    E_unocc = evals[unocc]

    Vx_nm = Vx_eig[np.ix_(occ, unocc)]
    Vy_mn = Vy_eig[np.ix_(unocc, occ)]

    dE = E_occ[:, None] - E_unocc[None, :]
    denom_xy = dE ** 2 + eta ** 2
    num_xy = np.imag(Vx_nm * Vy_mn.T)

    sigma_xy_anti = -(4.0 * np.pi / A_sys) * np.sum(num_xy / denom_xy)

    L_n = eta / (evals ** 2 + eta ** 2)
    L_outer = L_n[:, None] * L_n[None, :]

    Vx_sq = np.abs(Vx_eig) ** 2
    Vy_sq = np.abs(Vy_eig) ** 2
    VxVy_sym = np.real(Vx_eig * Vy_eig.conj())

    sigma_xx = (2.0 / A_sys) * np.sum(Vx_sq * L_outer)
    sigma_yy = (2.0 / A_sys) * np.sum(Vy_sq * L_outer)
    sigma_xy_sym = (2.0 / A_sys) * np.sum(VxVy_sym * L_outer)

    # Zero-cost DOS & orbital-projected DOS at E_F = 0
    w_ta = (
        np.sum(np.abs(evecs[:N_Ta_sites, :]) ** 2, axis=0)
        + np.sum(np.abs(evecs[N_sites:N_sites + N_Ta_sites, :]) ** 2, axis=0)
    )
    w_co = 1.0 - w_ta

    dos_EF = float(np.sum(L_n) / (np.pi * A_sys))
    dos_Ta_EF = float(np.sum(w_ta * L_n) / (np.pi * A_sys))
    dos_Co_EF = float(np.sum(w_co * L_n) / (np.pi * A_sys))
    min_abs_E = float(np.min(np.abs(evals)))

    dos_info = {
        "dos_EF": dos_EF,
        "dos_Ta_EF": dos_Ta_EF,
        "dos_Co_EF": dos_Co_EF,
        "min_abs_E": min_abs_E,
    }
    return float(sigma_xx), float(sigma_yy), float(sigma_xy_sym), float(sigma_xy_anti), dos_info


def evaluate_rotated_transport(sxx, syy, sxy_sym, sxy_anti, phi_deg):
    phi_rad = phi_deg * np.pi / 180.0
    cos_p = np.cos(phi_rad)
    sin_p = np.sin(phi_rad)

    R = np.array([
        [cos_p, sin_p],
        [-sin_p, cos_p]
    ])

    sigma_cryst = np.array([
        [sxx, sxy_sym + sxy_anti],
        [sxy_sym - sxy_anti, syy]
    ])

    sigma_rot = R @ sigma_cryst @ R.T
    rho_rot = np.linalg.inv(sigma_rot)

    return {
        "sigma_xx": float(sigma_rot[0, 0]),
        "sigma_yy": float(sigma_rot[1, 1]),
        "sigma_xy": float(sigma_rot[0, 1]),
        "sigma_yx": float(sigma_rot[1, 0]),
        "sigma_xy_sym": float(0.5 * (sigma_rot[0, 1] + sigma_rot[1, 0])),
        "sigma_xy_anti": float(0.5 * (sigma_rot[0, 1] - sigma_rot[1, 0])),
        "rho_xx": float(rho_rot[0, 0]),
        "rho_yy": float(rho_rot[1, 1]),
        "rho_xy": float(rho_rot[0, 1]),
        "rho_yx": float(rho_rot[1, 0]),
        "rho_xy_sym": float(0.5 * (rho_rot[0, 1] + rho_rot[1, 0])),
        "rho_xy_anti": float(0.5 * (rho_rot[0, 1] - rho_rot[1, 0])),
    }


# =============================================================================
# MULTIPROCESSING WORKER (1 THETA AT A TIME; 3 JOBS PER WORKER)
# =============================================================================

def run_single_theta(theta):
    J_CoTa_current = assigned_J * J_COTA_UNIT  # 10 x 0.028 = 0.280 eV, as before the J_Co change
    h_mag = assigned_h * tes_to_ev
    deg = theta * 180.0 / np.pi
    print(f"[Worker Start] {assigned_cfg} | h={assigned_h}T | chi={chi_label} | Theta={deg:5.1f} deg", flush=True)

    current_spins = cant_spins_to_theta(BASE_SPINS, theta, assigned_chi, h_mag)
    spin_diag = compute_spin_diagnostics(BASE_SPINS, current_spins)

    H, Vx, Vy = build_electronic_matrices(current_spins, 0.0, 0.0, J_CoTa_current, co_idx_map)
    evals, evecs = eigh(H)

    sxx, syy, sxy_sym, sxy_anti, dos_diag = compute_kubo_and_dos_zero_T(
        evals, evecs, Vx, Vy, eta_0, A_sys
    )

    phi_results = {}
    for phi_deg in phi_deg_vals:
        entry = evaluate_rotated_transport(sxx, syy, sxy_sym, sxy_anti, phi_deg)
        entry.update(dos_diag)
        entry.update(spin_diag)
        phi_results[phi_deg] = entry

    rxx_0 = phi_results[0.0]["rho_xx"]
    dos_0 = dos_diag["dos_EF"]
    cant_0 = spin_diag["mean_cant_angle_deg"]
    print(
        f"[Worker Done]  {assigned_cfg} | h={assigned_h}T | chi={chi_label} | Theta={deg:5.1f} deg | "
        f"rho_xx(0)={rxx_0:.5f} | DOS(EF)={dos_0:.4f} | mean_cant={cant_0:.2f} deg",
        flush=True
    )
    return theta, phi_results


# =============================================================================
# MAIN EXECUTION: 45 UNIQUE ANGLES ON 15 WORKERS (3 DIAGS / WORKER)
# =============================================================================

if __name__ == "__main__":
    params_file = out_dir / "parameters.txt"
    if not params_file.exists():
        try:
            with open(params_file, "x") as f:
                f.write(f"=== Phase 2A Dense Chi-Sweep Parameters (T=0 CANTED {assigned_cfg}, h={assigned_h}T) ===\n")
                f.write(f"Timestamp: {run_name_0}\n")
                f.write(f"Configuration: {assigned_cfg}\n")
                f.write(f"Half-Period Exact Symmetry Mirroring: True ({num_thetas_half} computed -> {2 * num_thetas_half} saved)\n")
                f.write(f"Clockwise Sample Rotation (theta -> -theta): {clockwise_sample_rotation}\n")
                f.write(f"Remnant Canting Saturation (p_sat): {p_sat}\n")
                f.write(f"Current Angles (phi_deg_vals): {phi_deg_vals}\n")
                f.write(f"Lattice Size (L): {L}\n")
                f.write(f"Broadening (eta_0): {eta_0} eV\n")
                f.write(f"Fixed Field (h_tesla): {assigned_h} T\n")
                f.write(f"Chi Sweep Grid: {chi_vals}\n")
                f.write(f"Tantalum Hopping (t): {t_Ta_intra} eV\n")
                f.write(f"Spin-Orbit (lambda_soc): {lambda_soc} eV\n")
                f.write(f"Cobalt Hopping (t_Co): {t_Co} eV\n")
                f.write(f"Kondo Exchange Base (J_Co): {J_Co} eV (J_mult={assigned_J})\n")
                f.write(f"Interlayer Hopping (V_CoTa): {V_CoTa} eV\n")
                f.write(f"Chemical Potential (mu_Ta): {mu_Ta} eV\n")
        except FileExistsError:
            pass

    # Exact 4-degree grid on [0, pi)
    theta_vals_half = np.linspace(0.0, np.pi, num_thetas_half, endpoint=False)
    results_by_phi = {phi: {} for phi in phi_deg_vals}

    completed = 0
    total_jobs = len(theta_vals_half)
    print(
        f"STARTING PHASE 2A EXECUTOR | Task {task_id}/{len(all_array_tasks)} | "
        f"{assigned_cfg} | chi={chi_label} | h={assigned_h}T | Jobs={total_jobs}",
        flush=True
    )

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(run_single_theta, th) for th in theta_vals_half]

        for future in concurrent.futures.as_completed(futures):
            completed += 1
            try:
                res_theta, res_phi_dict = future.result()
                for phi_deg, data_pt in res_phi_dict.items():
                    # Store both theta and exact symmetry-equivalent theta + pi
                    results_by_phi[phi_deg][float(res_theta)] = data_pt
                    results_by_phi[phi_deg][float(res_theta + np.pi)] = data_pt
                print(f"[Progress: {completed}/{total_jobs} unique angles finalized]", flush=True)
            except Exception as exc:
                print(f"Worker generated an exception: {exc}", flush=True)

    # Export 1 complete JSON per phi_deg (compatible with plot_peaks.py & plot_zfAMR.py)
    for phi_deg in phi_deg_vals:
        phi_label = f"{int(phi_deg)}" if float(phi_deg).is_integer() else f"{phi_deg}"
        json_export_data = {
            "metadata": {
                "run_name": run_name_0,
                "phase": assigned_cfg,
                "chunk_idx": 0,
                "half_period_mirrored": True,
                "num_unique_thetas": num_thetas_half,
                "L": L,
                "eta_0": eta_0,
                "h_tesla": assigned_h,
                "chi": assigned_chi,
                "alpha_chi_h0": float(assigned_chi * assigned_h),
                "phi_deg": float(phi_deg),
                "clockwise_sample_rotation": clockwise_sample_rotation,
                "p_sat": p_sat,
                "J_mult": assigned_J,
                "temperature_K": 0.0,
            },
            "results": []
        }

        for theta in sorted(results_by_phi[phi_deg].keys()):
            pt = results_by_phi[phi_deg][theta]
            row = {
                "theta_rad": float(theta),
                "theta_deg": float(theta * 180.0 / np.pi),
            }
            row.update(pt)
            json_export_data["results"].append(row)

        json_filepath = out_dir / (
            f"results_T0_{assigned_cfg}_h{assigned_h}_J{int(assigned_J)}_chi{chi_label}"
            f"_phi{phi_label}_chunk01.json"
        )
        with open(json_filepath, "w") as f:
            json.dump(json_export_data, f, indent=4)

        print(f"Saved {out_dir.name}/{json_filepath.name}", flush=True)

    print(f"\nTask {task_id}/{len(all_array_tasks)} ({assigned_cfg}, chi={chi_label}) complete!", flush=True)