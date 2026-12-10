# -*- coding: utf-8 -*-
import os
import datetime

# --- Setup SLURM Worker and Thread Allocation ---
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

total_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 100))
num_workers = max(int(total_cpus - 3), 1)
print(f"worker number set to {num_workers} ; for {total_cpus} cpus", flush=True)

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import eigh
import concurrent.futures
from pathlib import Path

# --- Setup Output Directory ---
output_dir = Path("JointModel_Coupled_NNNN_K0MK0tag_Superlattice_rotated")
output_dir.mkdir(parents=True, exist_ok=True)
run_name_0 = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# --- Global Lattice Parameters ---
L = 30
N_cells = L * L
N_Ta_sites = 2 * N_cells
N_Co_sites = N_cells // 3
N_sites = N_Ta_sites + N_Co_sites
N_states = 2 * N_sites

# --- Tantalum (TaS2) Parameters ---
t_Ta_intra = 0.7
t2_Ta_intra = 0.05 * t_Ta_intra
t3_Ta_intra = 0.15 * t_Ta_intra
t_Ta_inter = 0.065
lambda_soc = 0.2
mu_Ta = 2.5 * t_Ta_intra

# --- Cobalt (Co) Parameters ---
t_Co = -0.062 * t_Ta_intra
J_Co = 0.04 * t_Ta_intra # 0.028
mu_Co = 2.545 * t_Co

# --- Coupling Parameters ---
V_CoTa = 0.1 * t_Ta_intra
# MODERATE BOOST: Large enough to make the gap visible, small enough to preserve the Star of David
J_CoTa = 10 * J_Co # 0.28

# --- ARPES Grid & Resolution Parameters ---
eta = 0.015
k_res_2D = 400
k_res_1D = 300
E_res = 300

# Real-space Lattice vectors
a = 1.0
a1 = np.array([a, 0.0])
a2 = np.array([0.5 * a, np.sqrt(3.0) * a / 2.0])

d_Ta_A = np.array([0.0, 0.0])
d_Ta_B = np.array([0.5 * a, a / (2.0 * np.sqrt(3.0))])
d_Co = np.array([0.0, a / np.sqrt(3.0)])

# =========================================================================
# COBALT SUPERLATTICE RECIPROCAL BASIS & ROTATION LOGIC
# =========================================================================
a_co1 = a1 + a2
a_co2 = -a1 + 2 * a2

A_co = np.array([a_co1, a_co2])
B_co = 2 * np.pi * np.linalg.inv(A_co).T
b_co1 = B_co[0, :]
b_co2 = B_co[1, :]

# Base Path (0 Degrees)
K_pt = (2 * b_co1 + b_co2) / 3
M_pt = (b_co1 + b_co2) / 2
K_prime_pt = (b_co1 + 2 * b_co2) / 3


def rotate_cw(v, theta_deg):
    """Rotates a 2D vector clockwise by theta_deg"""
    theta = np.radians(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, s], [-s, c]])
    return R.dot(v)


# 60 Degree Rotated Path
K_pt_60 = rotate_cw(K_pt, 60)
M_pt_60 = rotate_cw(M_pt, 60)
K_prime_pt_60 = rotate_cw(K_prime_pt, 60)

# 120 Degree Rotated Path
K_pt_120 = rotate_cw(K_pt, 120)
M_pt_120 = rotate_cw(M_pt, 120)
K_prime_pt_120 = rotate_cw(K_prime_pt, 120)

k_res_half = k_res_1D // 2

# Path generation 0 degrees
path1_x_0 = np.linspace(K_pt[0], M_pt[0], k_res_half, endpoint=False)
path1_y_0 = np.linspace(K_pt[1], M_pt[1], k_res_half, endpoint=False)
path2_x_0 = np.linspace(M_pt[0], K_prime_pt[0], k_res_1D - k_res_half)
path2_y_0 = np.linspace(M_pt[1], K_prime_pt[1], k_res_1D - k_res_half)
k_path_x_0 = np.concatenate([path1_x_0, path2_x_0])
k_path_y_0 = np.concatenate([path1_y_0, path2_y_0])

# Path generation 60 degrees
path1_x_60 = np.linspace(K_pt_60[0], M_pt_60[0], k_res_half, endpoint=False)
path1_y_60 = np.linspace(K_pt_60[1], M_pt_60[1], k_res_half, endpoint=False)
path2_x_60 = np.linspace(M_pt_60[0], K_prime_pt_60[0], k_res_1D - k_res_half)
path2_y_60 = np.linspace(M_pt_60[1], K_prime_pt_60[1], k_res_1D - k_res_half)
k_path_x_60 = np.concatenate([path1_x_60, path2_x_60])
k_path_y_60 = np.concatenate([path1_y_60, path2_y_60])

# Path generation 120 degrees
path1_x_120 = np.linspace(K_pt_120[0], M_pt_120[0], k_res_half, endpoint=False)
path1_y_120 = np.linspace(K_pt_120[1], M_pt_120[1], k_res_half, endpoint=False)
path2_x_120 = np.linspace(M_pt_120[0], K_prime_pt_120[0], k_res_1D - k_res_half)
path2_y_120 = np.linspace(M_pt_120[1], K_prime_pt_120[1], k_res_1D - k_res_half)
k_path_x_120 = np.concatenate([path1_x_120, path2_x_120])
k_path_y_120 = np.concatenate([path1_y_120, path2_y_120])

# Shared momentum distance scalar
k_dist = np.zeros(k_res_1D)
for i in range(1, k_res_1D):
    # Lengths are invariant under rotation, we just need one array
    k_dist[i] = k_dist[i - 1] + np.sqrt(
        (k_path_x_60[i] - k_path_x_60[i - 1]) ** 2 + (k_path_y_60[i] - k_path_y_60[i - 1]) ** 2)

kx_vals = np.linspace(-5, 5, k_res_2D)
ky_vals = np.linspace(-5, 5, k_res_2D)
KX, KY = np.meshgrid(kx_vals, ky_vals)
KX_flat, KY_flat = KX.flatten(), KY.flatten()

# ZOOMED IN ENERGY SCALE: Focus tightly around the Fermi level
E_vals = np.linspace(-0.3, 0.3, E_res)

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


# Dictionary to store spectral arrays for the extra combined summary plot
summary_data = {}

for spin_order in ["tetrahedral", "stripe"]:
    run_name = spin_order + "_Rotated_" + run_name_0
    image_save_path = output_dir / f"Master_Dashboard_{run_name}.png"
    param_save_path = output_dir / f"Master_Dashboard_{run_name}.txt"

    with open(param_save_path, "w") as f:
        f.write(f"Run Date/Time: {datetime.datetime.now()}\n")
        f.write("-" * 30 + "\n")
        f.write(f"Lattice Size (L): {L}\n")
        f.write(f"Co Spin Order: {spin_order}\n")
        f.write(f"Ta In-plane Hopping (t1): {t_Ta_intra}\n")
        f.write(f"Ta NNN In-plane Hopping (t2): {t2_Ta_intra}\n")
        f.write(f"Ta NNNN In-plane Hopping (t3): {t3_Ta_intra}\n")
        f.write(f"Ta Vertical Hopping: {t_Ta_inter}\n")
        f.write(f"Ta SOC: {lambda_soc}\n")
        f.write(f"Ta Chemical Potential: {mu_Ta}\n")
        f.write(f"Co Hopping: {t_Co}\n")
        f.write(f"Co Kondo (J): {J_Co}\n")
        f.write(f"Co Chemical Potential: {mu_Co}\n")
        f.write(f"Co-Ta Coupling (V_CoTa): {V_CoTa}\n")
        f.write(f"Co-Ta Exchange (J_CoTa): {J_CoTa}\n")

    # --- 1. Build the Coupled Real-Space Hamiltonian ---
    H = np.zeros((N_states, N_states), dtype=np.complex128)
    R_x = np.zeros(N_sites)
    R_y = np.zeros(N_sites)

    for n1 in range(L):
        for n2 in range(L):
            i_Ta_A = get_ta_index(n1, n2, 0)
            i_Ta_B = get_ta_index(n1, n2, 1)

            R_x[i_Ta_A], R_y[i_Ta_A] = (n1 * a1 + n2 * a2 + d_Ta_A)[0], (n1 * a1 + n2 * a2 + d_Ta_A)[1]
            R_x[i_Ta_B], R_y[i_Ta_B] = (n1 * a1 + n2 * a2 + d_Ta_B)[0], (n1 * a1 + n2 * a2 + d_Ta_B)[1]

            H[i_Ta_A, i_Ta_A] += -mu_Ta
            H[i_Ta_B, i_Ta_B] += -mu_Ta
            H[i_Ta_A + N_sites, i_Ta_A + N_sites] += -mu_Ta
            H[i_Ta_B + N_sites, i_Ta_B + N_sites] += -mu_Ta

            # Inter-layer Ta-Ta
            for dn1, dn2 in [(0, 0), (-1, 0), (0, -1)]:
                nb = get_ta_index(n1 + dn1, n2 + dn2, 1)
                H[i_Ta_A, nb] += -t_Ta_inter
                H[nb, i_Ta_A] += -t_Ta_inter
                H[i_Ta_A + N_sites, nb + N_sites] += -t_Ta_inter
                H[nb + N_sites, i_Ta_A + N_sites] += -t_Ta_inter

            # Intra-layer Ta A Hopping
            for (dn1, dn2), sign in [((1, 0), 1), ((0, 1), -1), ((-1, 1), 1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                term_up = -t_Ta_intra + 1j * sign * lambda_soc
                term_down = -t_Ta_intra - 1j * sign * lambda_soc

                H[i_Ta_A, nn] += term_up
                H[nn, i_Ta_A] += np.conj(term_up)
                H[i_Ta_A + N_sites, nn + N_sites] += term_down
                H[nn + N_sites, i_Ta_A + N_sites] += np.conj(term_down)

            for dn1, dn2 in [(1, 1), (-1, 2), (2, -1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                H[i_Ta_A, nn] += -t2_Ta_intra
                H[nn, i_Ta_A] += -t2_Ta_intra
                H[i_Ta_A + N_sites, nn + N_sites] += -t2_Ta_intra
                H[nn + N_sites, i_Ta_A + N_sites] += -t2_Ta_intra

            for (dn1, dn2) in [(2, 0), (0, 2), (-2, 2)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                H[i_Ta_A, nn] += -t3_Ta_intra
                H[nn, i_Ta_A] += -t3_Ta_intra
                H[i_Ta_A + N_sites, nn + N_sites] += -t3_Ta_intra
                H[nn + N_sites, i_Ta_A + N_sites] += -t3_Ta_intra

            # Intra-layer Ta B Hopping
            for (dn1, dn2), sign in [((1, 0), -1), ((0, 1), 1), ((-1, 1), -1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                term_up = -t_Ta_intra + 1j * sign * lambda_soc
                term_down = -t_Ta_intra - 1j * sign * lambda_soc

                H[i_Ta_B, nn] += term_up
                H[nn, i_Ta_B] += np.conj(term_up)
                H[i_Ta_B + N_sites, nn + N_sites] += term_down
                H[nn + N_sites, i_Ta_B + N_sites] += np.conj(term_down)

            for dn1, dn2 in [(1, 1), (-1, 2), (2, -1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                H[i_Ta_B, nn] += -t2_Ta_intra
                H[nn, i_Ta_B] += -t2_Ta_intra
                H[i_Ta_B + N_sites, nn + N_sites] += -t2_Ta_intra
                H[nn + N_sites, i_Ta_B + N_sites] += -t2_Ta_intra

            for (dn1, dn2) in [(2, 0), (0, 2), (-2, 2)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                H[i_Ta_B, nn] += -t3_Ta_intra
                H[nn, i_Ta_B] += -t3_Ta_intra
                H[i_Ta_B + N_sites, nn + N_sites] += -t3_Ta_intra
                H[nn + N_sites, i_Ta_B + N_sites] += -t3_Ta_intra

            # Cobalt Superlattice & Exchange Topology
            if (n1 - n2) % 3 == 0:
                i_Co = get_co_index(n1, n2)
                R_x[i_Co], R_y[i_Co] = (n1 * a1 + n2 * a2 + d_Co)[0], (n1 * a1 + n2 * a2 + d_Co)[1]

                neighbors_Co = [
                    get_co_index(n1 + 1, n2 + 1), get_co_index(n1 - 1, n2 - 1),
                    get_co_index(n1 - 1, n2 + 2), get_co_index(n1 + 1, n2 - 2),
                    get_co_index(n1 + 2, n2 - 1), get_co_index(n1 - 2, n2 + 1)
                ]
                for nn_Co in neighbors_Co:
                    H[i_Co, nn_Co] += -t_Co
                    H[i_Co + N_sites, nn_Co + N_sites] += -t_Co

                m1 = (2 * n1 + n2) // 3
                m2 = (n2 - n1) // 3

                if spin_order == '120':
                    angle = (2.0 * np.pi / 3.0) * (2 * m1 + m2)
                    Sx, Sy, Sz = np.cos(angle), np.sin(angle), 0.0
                elif spin_order == 'stripe':
                    Sx, Sy, Sz = 0.0, 0.0, (-1) ** m1
                elif spin_order == 'tetrahedral':
                    Sx = (-1) ** m1 / np.sqrt(3)
                    Sy = (-1) ** m2 / np.sqrt(3)
                    Sz = (-1) ** (m1 + m2) / np.sqrt(3)

                S_norm = np.sqrt(Sx ** 2 + Sy ** 2 + Sz ** 2)
                Sx, Sy, Sz = Sx / S_norm, Sy / S_norm, Sz / S_norm

                H[i_Co, i_Co] += -J_Co * Sz - mu_Co
                H[i_Co + N_sites, i_Co + N_sites] += J_Co * Sz - mu_Co
                H[i_Co, i_Co + N_sites] += -J_Co * (Sx - 1j * Sy)
                H[i_Co + N_sites, i_Co] += -J_Co * (Sx + 1j * Sy)

                neighbors_Ta = [
                    get_ta_index(n1, n2, 0), get_ta_index(n1 - 1, n2 + 1, 0), get_ta_index(n1, n2 + 1, 0),
                    get_ta_index(n1, n2, 1), get_ta_index(n1 - 1, n2, 1), get_ta_index(n1 - 1, n2 + 1, 1)
                ]
                for nn_Ta in neighbors_Ta:
                    H[i_Co, nn_Ta] += -V_CoTa
                    nn_Ta_idx = nn_Ta
                    H[nn_Ta_idx, i_Co] += -V_CoTa
                    H[i_Co + N_sites, nn_Ta_idx + N_sites] += -V_CoTa
                    H[nn_Ta_idx + N_sites, i_Co + N_sites] += -V_CoTa

                    H[nn_Ta_idx, nn_Ta_idx] += -J_CoTa * Sz
                    H[nn_Ta_idx + N_sites, nn_Ta_idx + N_sites] += J_CoTa * Sz
                    H[nn_Ta_idx, nn_Ta_idx + N_sites] += -J_CoTa * (Sx - 1j * Sy)
                    H[nn_Ta_idx + N_sites, nn_Ta_idx] += -J_CoTa * (Sx + 1j * Sy)

    # --- 2. Diagonalize ---
    print(f"[{spin_order}] Diagonalizing {N_states}x{N_states} Coupled Hamiltonian...")
    evals, evecs = eigh(H)

    # ==========================================
    # PART A: FULL 2D FERMI SURFACE GRID
    # ==========================================
    print(f"[{spin_order}] Computing 2D Fermi Surface Grid...")
    valid_indices_2D = np.where(np.abs(evals) < 5 * eta)[0]


    def compute_k_weight_2D(idx):
        E_n = evals[idx]
        psi_n = evecs[:, idx]
        lorentzian = (eta / np.pi) / (E_n ** 2 + eta ** 2)

        psi_k_up = np.zeros_like(KX_flat, dtype=np.complex128)
        psi_k_down = np.zeros_like(KX_flat, dtype=np.complex128)

        for j in range(N_sites):
            escape_factor = 1.0 if (j < N_Ta_sites and j % 2 == 0) else (0.1 if j < N_Ta_sites else 0.5)
            exp_phase = np.exp(-1j * (KX_flat * R_x[j] + KY_flat * R_y[j])) * escape_factor
            psi_k_up += psi_n[j] * exp_phase
            psi_k_down += psi_n[j + N_sites] * exp_phase

        w_up = np.abs(psi_k_up) ** 2 * lorentzian
        w_down = np.abs(psi_k_down) ** 2 * lorentzian
        return w_up + w_down, w_up - w_down


    A_flat_2D = np.zeros_like(KX_flat)
    S_flat_2D = np.zeros_like(KX_flat)
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        results_2D = executor.map(compute_k_weight_2D, valid_indices_2D)
        for w_tot, s_z in results_2D:
            A_flat_2D += w_tot
            S_flat_2D += s_z

    A_k_2D = A_flat_2D.reshape(k_res_2D, k_res_2D)
    S_k_2D = S_flat_2D.reshape(k_res_2D, k_res_2D)
    mask_2D = A_k_2D > np.max(A_k_2D) * 0.1
    Spin_Pol_2D = np.zeros_like(S_k_2D)
    Spin_Pol_2D[mask_2D] = S_k_2D[mask_2D] / A_k_2D[mask_2D]

    # ==========================================
    # PART B: COMPUTING 0, 60 & 120 DEG PATHS
    # ==========================================
    print(f"[{spin_order}] Computing 1D Slices for 0 deg, 60 deg, and 120 deg Paths...")
    valid_indices_1D = np.where((evals >= np.min(E_vals) - 5 * eta) & (evals <= np.max(E_vals) + 5 * eta))[0]


    def compute_k_weight_1D(idx):
        E_n = evals[idx]
        psi_n = evecs[:, idx]

        psi_k_up_0 = np.zeros(k_res_1D, dtype=np.complex128)
        psi_k_down_0 = np.zeros(k_res_1D, dtype=np.complex128)
        psi_k_up_60 = np.zeros(k_res_1D, dtype=np.complex128)
        psi_k_down_60 = np.zeros(k_res_1D, dtype=np.complex128)
        psi_k_up_120 = np.zeros(k_res_1D, dtype=np.complex128)
        psi_k_down_120 = np.zeros(k_res_1D, dtype=np.complex128)

        for j in range(N_sites):
            escape_factor = 1.0 if (j < N_Ta_sites and j % 2 == 0) else (0.1 if j < N_Ta_sites else 0.5)

            # 0 degrees calculation
            phase_0 = k_path_x_0 * R_x[j] + k_path_y_0 * R_y[j]
            exp_phase_0 = np.exp(-1j * phase_0) * escape_factor
            psi_k_up_0 += psi_n[j] * exp_phase_0
            psi_k_down_0 += psi_n[j + N_sites] * exp_phase_0

            # 60 degrees calculation
            phase_60 = k_path_x_60 * R_x[j] + k_path_y_60 * R_y[j]
            exp_phase_60 = np.exp(-1j * phase_60) * escape_factor
            psi_k_up_60 += psi_n[j] * exp_phase_60
            psi_k_down_60 += psi_n[j + N_sites] * exp_phase_60

            # 120 degrees calculation
            phase_120 = k_path_x_120 * R_x[j] + k_path_y_120 * R_y[j]
            exp_phase_120 = np.exp(-1j * phase_120) * escape_factor
            psi_k_up_120 += psi_n[j] * exp_phase_120
            psi_k_down_120 += psi_n[j + N_sites] * exp_phase_120

        lorentzian = (eta / np.pi) / ((E_vals[None, :] - E_n) ** 2 + eta ** 2)

        tot_w_0 = np.abs(psi_k_up_0) ** 2 + np.abs(psi_k_down_0) ** 2
        tot_w_60 = np.abs(psi_k_up_60) ** 2 + np.abs(psi_k_down_60) ** 2
        spin_w_60 = np.abs(psi_k_up_60) ** 2 - np.abs(psi_k_down_60) ** 2

        tot_w_120 = np.abs(psi_k_up_120) ** 2 + np.abs(psi_k_down_120) ** 2
        spin_w_120 = np.abs(psi_k_up_120) ** 2 - np.abs(psi_k_down_120) ** 2

        return (tot_w_0[:, None] * lorentzian,
                tot_w_60[:, None] * lorentzian, spin_w_60[:, None] * lorentzian,
                tot_w_120[:, None] * lorentzian, spin_w_120[:, None] * lorentzian)


    A_kE_1D_0 = np.zeros((k_res_1D, E_res))
    A_kE_1D_60 = np.zeros((k_res_1D, E_res))
    S_kE_1D_60 = np.zeros((k_res_1D, E_res))
    A_kE_1D_120 = np.zeros((k_res_1D, E_res))
    S_kE_1D_120 = np.zeros((k_res_1D, E_res))

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        results_1D = executor.map(compute_k_weight_1D, valid_indices_1D)
        for a0, a60, s60, a120, s120 in results_1D:
            A_kE_1D_0 += a0
            A_kE_1D_60 += a60
            S_kE_1D_60 += s60
            A_kE_1D_120 += a120
            S_kE_1D_120 += s120

    mask_1D_60 = A_kE_1D_60 > np.max(A_kE_1D_60) * 0.05
    Spin_Pol_1D_60 = np.zeros_like(S_kE_1D_60)
    Spin_Pol_1D_60[mask_1D_60] = S_kE_1D_60[mask_1D_60] / A_kE_1D_60[mask_1D_60]

    mask_1D_120 = A_kE_1D_120 > np.max(A_kE_1D_120) * 0.05
    Spin_Pol_1D_120 = np.zeros_like(S_kE_1D_120)
    Spin_Pol_1D_120[mask_1D_120] = S_kE_1D_120[mask_1D_120] / A_kE_1D_120[mask_1D_120]

    # Save spectral arrays for the combined summary figure
    summary_data[spin_order] = {
        "A_k_2D": A_k_2D.copy(),
        "A_0": A_kE_1D_0.copy(),
        "A_60": A_kE_1D_60.copy(),
        "A_120": A_kE_1D_120.copy(),
    }

    # ==========================================
    # PART C: MASTER DASHBOARD PLOTTING (3x2) - KEPT IDENTICAL
    # ==========================================
    fig, axs = plt.subplots(3, 2, figsize=(16, 21))

    # Row 0: 2D Fermi Surface & Spin Maps (Backdrop for tracking paths)
    im00 = axs[0, 0].pcolormesh(KX, KY, A_k_2D, shading='auto', cmap='magma')
    axs[0, 0].set_title(f'2D Full Fermi Surface backdrop | {spin_order}')
    axs[0, 0].set_aspect('equal')
    axs[0, 0].set_xlabel('$k_x$')
    axs[0, 0].set_ylabel('$k_y$')
    # Plot rotated slice tracks
    axs[0, 0].plot(k_path_x_60, k_path_y_60, color='cyan', linestyle='--', linewidth=2, label="60 deg K-M-K'")
    axs[0, 0].plot(k_path_x_120, k_path_y_120, color='lime', linestyle='--', linewidth=2, label="120 deg K-M-K'")
    axs[0, 0].legend(loc="upper right")
    fig.colorbar(im00, ax=axs[0, 0])

    im01 = axs[0, 1].pcolormesh(KX, KY, Spin_Pol_2D, shading='auto', cmap='coolwarm', vmin=-1, vmax=1)
    axs[0, 1].set_title(f'2D Spin-Valley Map ($S_z$) | {spin_order}')
    axs[0, 1].set_aspect('equal')
    axs[0, 1].set_xlabel('$k_x$')
    axs[0, 1].set_ylabel('$k_y$')
    fig.colorbar(im01, ax=axs[0, 1], label='$S_z$ Polarization')

    # Shared ticks setup
    tick_locs = [k_dist[0], k_dist[k_res_half], k_dist[-1]]

    # Row 1: 60 Degree Rotated Path (Spectral Weight and Spin)
    K_DIST, E_GRID = np.meshgrid(k_dist, E_vals, indexing='ij')

    im10 = axs[1, 0].pcolormesh(K_DIST, E_GRID, A_kE_1D_60, shading='auto', cmap='magma')
    axs[1, 0].set_title(f'1D Spectral Weight | 60 deg Rotated Path')
    axs[1, 0].axvline(x=k_dist[k_res_half], color='w', linestyle=':', linewidth=2, alpha=0.8)
    axs[1, 0].set_ylabel('Energy $E$ (eV)')
    tick_labels_60 = ["K_co (60 deg)", "M_co (60 deg)", "K'_co (60 deg)"]
    axs[1, 0].set_xticks(tick_locs)
    axs[1, 0].set_xticklabels(tick_labels_60)
    fig.colorbar(im10, ax=axs[1, 0])

    im11 = axs[1, 1].pcolormesh(K_DIST, E_GRID, Spin_Pol_1D_60, shading='auto', cmap='coolwarm', vmin=-1, vmax=1)
    axs[1, 1].set_title(f'1D Spin Polarization | 60 deg Rotated Path')
    axs[1, 1].axvline(x=k_dist[k_res_half], color='k', linestyle=':', linewidth=2, alpha=0.8)
    axs[1, 1].set_xticks(tick_locs)
    axs[1, 1].set_xticklabels(tick_labels_60)
    fig.colorbar(im11, ax=axs[1, 1], label='$S_z$ Polarization')

    # Row 2: 120 Degree Rotated Path (Spectral Weight and Spin)
    im20 = axs[2, 0].pcolormesh(K_DIST, E_GRID, A_kE_1D_120, shading='auto', cmap='magma')
    axs[2, 0].set_title(f'1D Spectral Weight | 120 deg Rotated Path')
    axs[2, 0].axvline(x=k_dist[k_res_half], color='w', linestyle=':', linewidth=2, alpha=0.8)
    axs[2, 0].set_ylabel('Energy $E$ (eV)')
    axs[2, 0].set_xlabel('Superlattice Momentum Trajectory')
    tick_labels_120 = ["K_co (120 deg)", "M_co (120 deg)", "K'_co (120 deg)"]
    axs[2, 0].set_xticks(tick_locs)
    axs[2, 0].set_xticklabels(tick_labels_120)
    fig.colorbar(im20, ax=axs[2, 0])

    im21 = axs[2, 1].pcolormesh(K_DIST, E_GRID, Spin_Pol_1D_120, shading='auto', cmap='coolwarm', vmin=-1, vmax=1)
    axs[2, 1].set_title(f'1D Spin Polarization | 120 deg Rotated Path')
    axs[2, 1].axvline(x=k_dist[k_res_half], color='k', linestyle=':', linewidth=2, alpha=0.8)
    axs[2, 1].set_xlabel('Superlattice Momentum Trajectory')
    axs[2, 1].set_xticks(tick_locs)
    axs[2, 1].set_xticklabels(tick_labels_120)
    fig.colorbar(im21, ax=axs[2, 1], label='$S_z$ Polarization')

    plt.tight_layout()
    plt.savefig(image_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[{spin_order}] Superlattice Dashboard successfully saved to: {image_save_path.resolve()}\n")


# =========================================================================
# PART D: EXTRA COMPACT SUMMARY PLOT (FERMI SURFACE + 3Q vs 1Q DOUBLE VHS)
# =========================================================================
print("Generating combined Group/Professor Summary Plot (3Q vs 1Q Double VHS)...")
summary_save_path = output_dir / f"Summary_DoubleVHS_3Q_vs_1Q_{run_name_0}.pdf"

fig = plt.figure(figsize=(18, 8.2))
# Column 1 (0.10) acts as a dedicated spacer shifting the 6-panel block slightly right
# while keeping the 2D plot (col 0) and 1D colorbar (col 5) anchored in place.
gs = gridspec.GridSpec(
    2, 6,
    width_ratios=[1.35, 0.10, 1.0, 1.0, 1.0, 0.05],
    wspace=0.14,
    hspace=0.25
)

# --- 1. Left Panel (Spanning Both Rows): 2D Fermi Surface + 3 Color-Coded Cuts ---
ax_fs = fig.add_subplot(gs[:, 0])
im_fs = ax_fs.pcolormesh(
    KX, KY, summary_data["tetrahedral"]["A_k_2D"],
    shading='auto', cmap='magma', rasterized=True
)
ax_fs.set_title("2D ARPES Fermi Surface\n& Superlattice $K - M - K'$ Cuts", fontsize=13, fontweight='bold', pad=10)
ax_fs.set_aspect('equal')
ax_fs.set_xlabel('$k_x$ ($1/a$)', fontsize=11)
ax_fs.set_ylabel('$k_y$ ($1/a$)', fontsize=11)

# Faintly outline the remaining 3 edges of the Co Superlattice BZ hexagon for visual clarity
for rot_deg in [180, 240, 300]:
    v1 = rotate_cw(K_pt, rot_deg)
    v2 = rotate_cw(K_prime_pt, rot_deg)
    ax_fs.plot([v1[0], v2[0]], [v1[1], v2[1]], color='white', linestyle=':', linewidth=1.2, alpha=0.45)

# Color-coded paths for the 3 rotations (0, 60, 120 deg)
cut_colors = {
    0: "#FFD700",    # Gold
    60: "#00FFFF",   # Cyan
    120: "#00FF00"   # Lime
}

ax_fs.plot(k_path_x_0, k_path_y_0, color=cut_colors[0], linestyle='--', linewidth=2.8, label=r"$0^\circ$ Cut ($K - M - K'$)")
ax_fs.plot(k_path_x_60, k_path_y_60, color=cut_colors[60], linestyle='--', linewidth=2.8, label=r"$60^\circ$ Cut ($K - M - K'$)")
ax_fs.plot(k_path_x_120, k_path_y_120, color=cut_colors[120], linestyle='--', linewidth=2.8, label=r"$120^\circ$ Cut ($K - M - K'$)")

# Mark the 3 M_co saddle points on the 2D map
for deg, m_vec in [(0, M_pt), (60, M_pt_60), (120, M_pt_120)]:
    ax_fs.scatter(m_vec[0], m_vec[1], color=cut_colors[deg], edgecolor='black', s=55, zorder=6)

ax_fs.legend(loc="upper right", fontsize=9.5, framealpha=0.85, facecolor="#1a1a1a", labelcolor="white")
cbar_fs = fig.colorbar(im_fs, ax=ax_fs, fraction=0.046, pad=0.04, orientation='horizontal')
cbar_fs.set_label("2D Spectral Weight $A(\mathbf{k}, E_F)$", fontsize=10)

# --- 2. Right 2x3 Grid: 1D Cuts for 3Q (Top Row) and 1Q (Bottom Row) ---
K_DIST, E_GRID = np.meshgrid(k_dist, E_vals, indexing='ij')
tick_locs = [k_dist[0], k_dist[k_res_half], k_dist[-1]]

# Shared color scale across all 6 1D panels for direct comparison
vmax_1D = max(
    np.max(summary_data["tetrahedral"]["A_0"]),
    np.max(summary_data["tetrahedral"]["A_60"]),
    np.max(summary_data["tetrahedral"]["A_120"]),
    np.max(summary_data["stripe"]["A_0"]),
    np.max(summary_data["stripe"]["A_60"]),
    np.max(summary_data["stripe"]["A_120"])
)

cuts_info = [
    (0, "A_0", r"$0^\circ$ Cut"),
    (60, "A_60", r"$60^\circ$ Cut"),
    (120, "A_120", r"$120^\circ$ Cut")
]

row_configs = [
    ("tetrahedral", "3Q", {0: True, 60: True, 120: True}),
    ("stripe", "1Q", {0: True, 60: False, 120: True})
]

for row_idx, (phase_key, phase_label, vhs_map) in enumerate(row_configs):
    for col_idx, (deg, arr_key, cut_title) in enumerate(cuts_info):
        # col_idx + 2 skips column 1 (the spacer column)
        ax = fig.add_subplot(gs[row_idx, col_idx + 2])
        A_slice = summary_data[phase_key][arr_key]

        im_1d = ax.pcolormesh(K_DIST, E_GRID, A_slice, shading='auto', cmap='magma', vmin=0, vmax=vmax_1D, rasterized=True)
        ax.axvline(x=k_dist[k_res_half], color='white', linestyle=':', linewidth=1.6, alpha=0.8)

        # Color-code the subplot border to match the cut line on the Fermi surface
        for spine in ax.spines.values():
            spine.set_edgecolor(cut_colors[deg])
            spine.set_linewidth(2.8)

        # Badge indicating Double VHS vs Single VHS
        has_double_vhs = vhs_map[deg]
        badge_text = "Double VHS" if has_double_vhs else "Single VHS (No Split)"
        badge_bg = "#1b5e20" if has_double_vhs else "#b71c1c"
        ax.text(
            0.5, 0.91, badge_text,
            transform=ax.transAxes,
            ha='center', va='top',
            fontsize=10, fontweight='bold', color='white',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=badge_bg, edgecolor='white', alpha=0.9)
        )

        # Inset phase label ("3Q" or "1Q") at bottom-right in white text
        ax.text(
            0.95, 0.05, phase_label,
            transform=ax.transAxes,
            ha='right', va='bottom',
            fontsize=11, fontweight='bold', color='white',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#1a1a1a', edgecolor='white', alpha=0.85)
        )

        # Top row gets column headers
        if row_idx == 0:
            ax.set_title(f"{cut_title} ($K_{{co}} - M_{{co}} - K'_{{co}}$)", fontsize=12, fontweight='bold', pad=8)

        # Leftmost 1D column gets a standard y-axis Energy label
        if col_idx == 0:
            ax.set_ylabel("Energy (eV)", fontsize=11, fontweight='bold', labelpad=4)
        else:
            ax.set_yticklabels([])

        # Bottom row gets K - M - K' momentum ticks
        ax.set_xticks(tick_locs)
        if row_idx == 1:
            ax.set_xticklabels([r"$K_{\mathrm{co}}$", r"$M_{\mathrm{co}}$", r"$K'_{\mathrm{co}}$"], fontsize=11, fontweight='bold')
        else:
            ax.set_xticklabels([])

# Shared Colorbar on the far right (column 5) for the 1D Cuts
cbar_ax = fig.add_subplot(gs[:, 5])
cbar_1d = fig.colorbar(im_1d, cax=cbar_ax)
cbar_1d.set_label("1D Spectral Weight $A(k, E)$", fontsize=11, fontweight='bold')

fig.suptitle(
    "Superlattice ARPES Comparison: 3Q Broken (Double VHS in 3/3 Cuts) vs. 1Q Stripes (Double VHS in 2/3 Cuts)",
    fontsize=14, fontweight='bold', y=0.98
)

plt.savefig(summary_save_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Combined Summary Plot successfully saved to: {summary_save_path.resolve()}")