import os

# --- Setup SLURM Worker and Thread Allocation ---
ratio = 10 / 9
os.environ["OPENBLAS_NUM_THREADS"] = str(int(ratio))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

total_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 100))
num_workers = int(total_cpus / ratio)
print(f"worker number set to {num_workers} ; for {total_cpus} cpus", flush=True)

import datetime
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
import concurrent.futures
from pathlib import Path

# --- Setup Output Directory ---
output_dir = Path("JointModel_Coupled_NNNN_K0MK0tag_Superlattice_0T_pos_t3is0_15")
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
t2_Ta_intra = 0.05 * t_Ta_intra  # Weak NNN mass-tuning
t3_Ta_intra = 0.15 * t_Ta_intra  # MAGIC RATIO: 0.125
t_Ta_inter = 0.065
lambda_soc = 0.2
mu_Ta = 2.5 * t_Ta_intra

# =========================================================================
# PHYSICS TOGGLES: Rashba SOC & Nematic Strain
# =========================================================================
lambda_rashba = 0  # Set > 0 to introduce Rashba SOC
nematic_strain = 0  # Kept at 0 to avoid unphysical double VHS
# =========================================================================

# --- Cobalt (Co) Parameters ---
t_Co = -0.062 * t_Ta_intra
J_Co = 0.04 * t_Ta_intra
mu_Co = 2.545 * t_Co

# --- Coupling Parameters ---
V_CoTa = 0.1 * t_Ta_intra
J_CoTa = 1.0 * J_Co

# --- Exact Zero Field Scaling ---
B_field_Tesla = 0.0
B_x = 0.0
B_y = 0.0
chi_Co = 100.0

# --- ARPES Grid & Resolution Parameters ---
eta = 0.05
k_res_2D = 400
k_res_1D = 300
E_res = 200

# Real-space Lattice vectors
a = 1.0
a1 = np.array([a, 0.0])
a2 = np.array([0.5 * a, np.sqrt(3.0) * a / 2.0])

d_Ta_A = np.array([0.0, 0.0])
d_Ta_B = np.array([0.5 * a, a / (2.0 * np.sqrt(3.0))])
d_Co = np.array([0.0, a / np.sqrt(3.0)])

# =========================================================================
# COBALT SUPERLATTICE RECIPROCAL BASIS DEFINITIONS
# =========================================================================
a_co1 = a1 + a2
a_co2 = -a1 + 2 * a2

A_co = np.array([a_co1, a_co2])
B_co = 2 * np.pi * np.linalg.inv(A_co).T
b_co1 = B_co[0, :]
b_co2 = B_co[1, :]

K_pt = (2 * b_co1 + b_co2) / 3
M_pt = (b_co1 + b_co2) / 2
K_prime_pt = (b_co1 + 2 * b_co2) / 3

k_res_half = k_res_1D // 2
path1_x = np.linspace(K_pt[0], M_pt[0], k_res_half, endpoint=False)
path1_y = np.linspace(K_pt[1], M_pt[1], k_res_half, endpoint=False)
path2_x = np.linspace(M_pt[0], K_prime_pt[0], k_res_1D - k_res_half)
path2_y = np.linspace(M_pt[1], K_prime_pt[1], k_res_1D - k_res_half)

k_path_x = np.concatenate([path1_x, path2_x])
k_path_y = np.concatenate([path1_y, path2_y])

k_dist = np.zeros(k_res_1D)
for i in range(1, k_res_1D):
    k_dist[i] = k_dist[i - 1] + np.sqrt((k_path_x[i] - k_path_x[i - 1]) ** 2 + (k_path_y[i] - k_path_y[i - 1]) ** 2)

kx_vals = np.linspace(-5, 5, k_res_2D)
ky_vals = np.linspace(-5, 5, k_res_2D)
KX, KY = np.meshgrid(kx_vals, ky_vals)
KX_flat, KY_flat = KX.flatten(), KY.flatten()
E_vals = np.linspace(-1.0, 1.0, E_res)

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


for spin_order in ["tetrahedral", "stripe", "120"]:
    run_name = spin_order + "_Superlattice_" + run_name_0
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
        f.write(f"Rashba SOC Toggle: {lambda_rashba}\n")
        f.write(f"Nematic Strain Toggle: {nematic_strain}\n")
        f.write(f"Co Hopping: {t_Co}\n")
        f.write(f"Co Kondo (J): {J_Co}\n")
        f.write(f"Co Chemical Potential: {mu_Co}\n")
        f.write(f"Co-Ta Coupling (V_CoTa): {V_CoTa}\n")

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
            neighbors_B = [get_ta_index(n1, n2, 1), get_ta_index(n1 - 1, n2, 1), get_ta_index(n1, n2 - 1, 1)]
            for nb in neighbors_B:
                H[i_Ta_A, nb] += -t_Ta_inter
                H[nb, i_Ta_A] += -t_Ta_inter
                H[i_Ta_A + N_sites, nb + N_sites] += -t_Ta_inter
                H[nb + N_sites, i_Ta_A + N_sites] += -t_Ta_inter

            # ==============================================================
            # Intra-layer Ta A Hopping (t1, t2, t3)
            # ==============================================================
            # Nearest Neighbor (t1) - Distance a
            for (dn1, dn2), sign in [((1, 0), 1), ((0, 1), -1), ((-1, 1), 1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                dr = dn1 * a1 + dn2 * a2
                strain_factor = (1.0 + nematic_strain) if dn1 == 1 else 1.0
                t_mod = -t_Ta_intra * strain_factor
                term_up = t_mod + 1j * sign * lambda_soc
                term_down = t_mod - 1j * sign * lambda_soc

                H[i_Ta_A, nn] += term_up
                H[nn, i_Ta_A] += np.conj(term_up)
                H[i_Ta_A + N_sites, nn + N_sites] += term_down
                H[nn + N_sites, i_Ta_A + N_sites] += np.conj(term_down)

                if lambda_rashba > 0:
                    r_term = lambda_rashba * (dr[1] + 1j * dr[0])
                    H[i_Ta_A, nn + N_sites] += r_term
                    H[nn, i_Ta_A + N_sites] += -r_term

            # Next-Nearest Neighbor (t2) - Distance sqrt(3)a
            for dn1, dn2 in [(1, 1), (-1, 2), (2, -1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                H[i_Ta_A, nn] += -t2_Ta_intra
                H[nn, i_Ta_A] += -t2_Ta_intra
                H[i_Ta_A + N_sites, nn + N_sites] += -t2_Ta_intra
                H[nn + N_sites, i_Ta_A + N_sites] += -t2_Ta_intra

            # Third-Nearest Neighbor (t3) - Distance 2a (The Circularizer)
            for (dn1, dn2) in [(2, 0), (0, 2), (-2, 2)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                H[i_Ta_A, nn] += -t3_Ta_intra
                H[nn, i_Ta_A] += -t3_Ta_intra
                H[i_Ta_A + N_sites, nn + N_sites] += -t3_Ta_intra
                H[nn + N_sites, i_Ta_A + N_sites] += -t3_Ta_intra

            # ==============================================================
            # Intra-layer Ta B Hopping (t1, t2, t3)
            # ==============================================================
            # Nearest Neighbor (t1) - Distance a
            for (dn1, dn2), sign in [((1, 0), -1), ((0, 1), 1), ((-1, 1), -1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                dr = dn1 * a1 + dn2 * a2
                strain_factor = (1.0 + nematic_strain) if dn1 == 1 else 1.0
                t_mod = -t_Ta_intra * strain_factor
                term_up = t_mod + 1j * sign * lambda_soc
                term_down = t_mod - 1j * sign * lambda_soc

                H[i_Ta_B, nn] += term_up
                H[nn, i_Ta_B] += np.conj(term_up)
                H[i_Ta_B + N_sites, nn + N_sites] += term_down
                H[nn + N_sites, i_Ta_B + N_sites] += np.conj(term_down)

                if lambda_rashba > 0:
                    r_term = lambda_rashba * (dr[1] + 1j * dr[0])

                    # Upper triangle
                    H[i_Ta_A, nn + N_sites] += r_term
                    H[nn, i_Ta_A + N_sites] += -r_term

                    # Lower triangle (Hermitian conjugates)
                    H[nn + N_sites, i_Ta_A] += np.conj(r_term)
                    H[i_Ta_A + N_sites, nn] += np.conj(-r_term)

            # Next-Nearest Neighbor (t2) - Distance sqrt(3)a
            for dn1, dn2 in [(1, 1), (-1, 2), (2, -1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                H[i_Ta_B, nn] += -t2_Ta_intra
                H[nn, i_Ta_B] += -t2_Ta_intra
                H[i_Ta_B + N_sites, nn + N_sites] += -t2_Ta_intra
                H[nn + N_sites, i_Ta_B + N_sites] += -t2_Ta_intra

            # Third-Nearest Neighbor (t3) - Distance 2a (The Circularizer)
            for (dn1, dn2) in [(2, 0), (0, 2), (-2, 2)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                H[i_Ta_B, nn] += -t3_Ta_intra
                H[nn, i_Ta_B] += -t3_Ta_intra
                H[i_Ta_B + N_sites, nn + N_sites] += -t3_Ta_intra
                H[nn + N_sites, i_Ta_B + N_sites] += -t3_Ta_intra

            # ==============================================================
            # Cobalt Superlattice
            # ==============================================================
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
    # PART B: HIGH-SYMMETRY SUPERLATTICE K-M-K' CUT
    # ==========================================
    print(f"[{spin_order}] Computing 1D Superlattice Path Slice...")
    valid_indices_1D = np.where((evals >= np.min(E_vals) - 5 * eta) & (evals <= np.max(E_vals) + 5 * eta))[0]


    def compute_k_weight_1D(idx):
        E_n = evals[idx]
        psi_n = evecs[:, idx]

        psi_k_up = np.zeros(k_res_1D, dtype=np.complex128)
        psi_k_down = np.zeros(k_res_1D, dtype=np.complex128)

        for j in range(N_sites):
            escape_factor = 1.0 if (j < N_Ta_sites and j % 2 == 0) else (0.1 if j < N_Ta_sites else 0.5)
            exp_phase = np.exp(-1j * (k_path_x * R_x[j] + k_path_y * R_y[j])) * escape_factor
            psi_k_up += psi_n[j] * exp_phase
            psi_k_down += psi_n[j + N_sites] * exp_phase

        tot_w = np.abs(psi_k_up) ** 2 + np.abs(psi_k_down) ** 2
        spin_w = np.abs(psi_k_up) ** 2 - np.abs(psi_k_down) ** 2
        lorentzian = (eta / np.pi) / ((E_vals[None, :] - E_n) ** 2 + eta ** 2)
        return tot_w[:, None] * lorentzian, spin_w[:, None] * lorentzian


    A_kE_1D = np.zeros((k_res_1D, E_res))
    S_kE_1D = np.zeros((k_res_1D, E_res))
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        results_1D = executor.map(compute_k_weight_1D, valid_indices_1D)
        for a_c, s_c in results_1D:
            A_kE_1D += a_c
            S_kE_1D += s_c

    mask_1D = A_kE_1D > np.max(A_kE_1D) * 0.05
    Spin_Pol_1D = np.zeros_like(S_kE_1D)
    Spin_Pol_1D[mask_1D] = S_kE_1D[mask_1D] / A_kE_1D[mask_1D]

    # ==========================================
    # PART C: MASTER DASHBOARD PLOTTING (2x2)
    # ==========================================
    fig, axs = plt.subplots(2, 2, figsize=(16, 14))

    # Panel [0,0]: 2D Full Spectral Weight (Backdrop ARPES)
    im00 = axs[0, 0].pcolormesh(KX, KY, A_k_2D, shading='auto', cmap='magma')
    axs[0, 0].set_title(f'2D Full Fermi Surface backdrop | {spin_order}')
    axs[0, 0].set_aspect('equal')
    axs[0, 0].set_xlabel('$k_x$')
    axs[0, 0].set_ylabel('$k_y$')
    axs[0, 0].plot(k_path_x, k_path_y, color='cyan', linestyle='--', linewidth=2, label="Superlattice K-M-K'")
    axs[0, 0].scatter([K_pt[0], M_pt[0], K_prime_pt[0]], [K_pt[1], M_pt[1], K_prime_pt[1]], color='cyan', zorder=5)
    axs[0, 0].legend(loc="upper right")
    fig.colorbar(im00, ax=axs[0, 0])

    # Panel [0,1]: 2D Full Spin Texture
    im01 = axs[0, 1].pcolormesh(KX, KY, Spin_Pol_2D, shading='auto', cmap='coolwarm', vmin=-1, vmax=1)
    axs[0, 1].set_title(f'2D Spin-Valley Map ($S_z$) | {spin_order}')
    axs[0, 1].set_aspect('equal')
    axs[0, 1].set_xlabel('$k_x$')
    axs[0, 1].set_ylabel('$k_y$')
    axs[0, 1].scatter([K_pt[0], M_pt[0], K_prime_pt[0]], [K_pt[1], M_pt[1], K_prime_pt[1]], color='black', zorder=5)
    fig.colorbar(im01, ax=axs[0, 1], label='$S_z$ Polarization')

    # Panel [1,0]: 1D Energy Cut along Superlattice Path
    K_DIST, E_GRID = np.meshgrid(k_dist, E_vals, indexing='ij')
    im10 = axs[1, 0].pcolormesh(K_DIST, E_GRID, A_kE_1D, shading='auto', cmap='magma')
    axs[1, 0].set_title(f'1D ARPES Slice $A(k, E)$ along Superlattice $K-M-K^\prime$')
    axs[1, 0].axvline(x=k_dist[k_res_half], color='w', linestyle=':', linewidth=2, alpha=0.8)
    axs[1, 0].set_ylabel('Energy $E$ (eV)')
    axs[1, 0].set_xlabel('Superlattice Momentum Trajectory')
    tick_locs = [k_dist[0], k_dist[k_res_half], k_dist[-1]]
    tick_labels = ['K_co', 'M_co', 'K\'_co']
    axs[1, 0].set_xticks(tick_locs)
    axs[1, 0].set_xticklabels(tick_labels)
    fig.colorbar(im10, ax=axs[1, 0])

    # Panel [1,1]: 1D Spin Texture Cut along Superlattice Path
    im11 = axs[1, 1].pcolormesh(K_DIST, E_GRID, Spin_Pol_1D, shading='auto', cmap='coolwarm', vmin=-1, vmax=1)
    axs[1, 1].set_title(f'1D ARPES Spin Polarization Cut')
    axs[1, 1].axvline(x=k_dist[k_res_half], color='k', linestyle=':', linewidth=2, alpha=0.8)
    axs[1, 1].set_ylabel('Energy $E$ (eV)')
    axs[1, 1].set_xlabel('Superlattice Momentum Trajectory')
    axs[1, 1].set_xticks(tick_locs)
    axs[1, 1].set_xticklabels(tick_labels)
    fig.colorbar(im11, ax=axs[1, 1], label='$S_z$ Polarization')

    plt.tight_layout()
    plt.savefig(image_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[{spin_order}] Superlattice Dashboard successfully saved to: {image_save_path.resolve()}\n")