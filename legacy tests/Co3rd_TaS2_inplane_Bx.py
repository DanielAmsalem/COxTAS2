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
output_dir = Path("JointModel_Coupled_Nematic_5T")
output_dir.mkdir(parents=True, exist_ok=True)
run_name_0 = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# --- Global Lattice Parameters ---
L = 30
N_cells = L * L
N_Ta_sites = 2 * N_cells
N_Co_sites = N_cells // 3
N_sites = N_Ta_sites + N_Co_sites
N_states = 2 * N_sites

# --- Tantalum (TaS2) Parameters (Hamiltonian natively in eV) ---
# Derived from experimental effective mass: hbar^2/2m* ~ 5.8 eV*A^2 -> t_intra = 0.7 eV
t_Ta_intra = 0.7
t_Ta_inter = 0.065
lambda_soc = 0.2       # Delta_soc = 0.6 eV*A -> A ~ 3
mu_Ta = 2.5 * t_Ta_intra

# --- Cobalt (Co) Parameters ---
t_Co = -0.062 * t_Ta_intra
J_Co = 0.04 * t_Ta_intra
mu_Co = 2.545 * t_Co

# --- Coupling Parameters ---
V_CoTa = 0.0 * t_Ta_intra    # Kinetic Hopping
J_CoTa = 1.0 * J_Co          # Interlayer Kondo Scattering

# --- Corrected Magnetic Field Scaling (in eV) ---
# g * mu_B = 2.0 * 5.788e-5 eV/T = 1.1576e-4 eV/T
g_mu_B_eV = 0.00011576
B_field_Tesla = 5.0          # The 5T experimental threshold
B_x = B_field_Tesla * g_mu_B_eV
B_y = 0.0

# The highly frustrated Co lattice has a massive susceptibility threshold
# We boost this to simulate the Kondo "Giant Zeeman" amplification
chi_Co = 100.0

# --- ARPES Parameters ---
eta = 0.05
k_res = 500

# Lattice vectors
a = 1.0
a1 = np.array([a, 0.0])
a2 = np.array([0.5 * a, np.sqrt(3.0) * a / 2.0])

d_Ta_A = np.array([0.0, 0.0])
d_Ta_B = np.array([0.5 * a, a / (2.0 * np.sqrt(3.0))])
d_Co   = np.array([0.0, a / np.sqrt(3.0)])

# --- Map Cobalt Sites (1/3 Filling) ---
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
    run_name = spin_order + "_" + run_name_0
    image_save_path = output_dir / f"Joint_FS_{run_name}.png"
    param_save_path = output_dir / f"Joint_FS_{run_name}.txt"

    with open(param_save_path, "w") as f:
        f.write(f"Run Date/Time: {datetime.datetime.now()}\n")
        f.write("-" * 30 + "\n")
        f.write(f"Lattice Size (L): {L}\n")
        f.write(f"Ta In-plane Hopping: {t_Ta_intra}\n")
        f.write(f"Ta Vertical Hopping: {t_Ta_inter}\n")
        f.write(f"Ta SOC: {lambda_soc}\n")
        f.write(f"Ta Chemical Potential: {mu_Ta}\n")
        f.write(f"Co Hopping: {t_Co}\n")
        f.write(f"Co Intra-layer Kondo (J_Co): {J_Co}\n")
        f.write(f"Co Spin Order: {spin_order}\n")
        f.write(f"Co Chemical Potential: {mu_Co}\n")
        f.write(f"Co-Ta Kinetic Coupling (V_CoTa): {V_CoTa}\n")
        f.write(f"Co-Ta Kondo Scattering (J_CoTa): {J_CoTa}\n")
        f.write(f"B Field (Tesla): {B_field_Tesla}\n")
        f.write(f"Zeeman Constant (g_mu_B_eV): {g_mu_B_eV}\n")
        f.write(f"Co Spin Susceptibility (chi_Co): {chi_Co}\n")
        f.write(f"Allocated CPUs: {total_cpus}\n")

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

            # ==========================================
            # BLOCK 1: TANTALUM BILAYER
            # ==========================================
            H[i_Ta_A, i_Ta_A] += -mu_Ta
            H[i_Ta_B, i_Ta_B] += -mu_Ta
            H[i_Ta_A + N_sites, i_Ta_A + N_sites] += -mu_Ta
            H[i_Ta_B + N_sites, i_Ta_B + N_sites] += -mu_Ta

            # Accurate Bare Zeeman on Ta Electrons: +1/2 g mu_B (sigma dot B)
            H[i_Ta_A, i_Ta_A + N_sites] += 0.5 * (B_x - 1j * B_y)
            H[i_Ta_A + N_sites, i_Ta_A] += 0.5 * (B_x + 1j * B_y)
            H[i_Ta_B, i_Ta_B + N_sites] += 0.5 * (B_x - 1j * B_y)
            H[i_Ta_B + N_sites, i_Ta_B] += 0.5 * (B_x + 1j * B_y)

            neighbors_B = [get_ta_index(n1, n2, 1), get_ta_index(n1-1, n2, 1), get_ta_index(n1, n2-1, 1)]
            for nb in neighbors_B:
                H[i_Ta_A, nb] += -t_Ta_inter
                H[nb, i_Ta_A] += -t_Ta_inter
                H[i_Ta_A + N_sites, nb + N_sites] += -t_Ta_inter
                H[nb + N_sites, i_Ta_A + N_sites] += -t_Ta_inter

            nnn_A = [(get_ta_index(n1+1, n2, 0), 1), (get_ta_index(n1, n2+1, 0), -1), (get_ta_index(n1-1, n2+1, 0), 1)]
            for nn, sign in nnn_A:
                term_up = -t_Ta_intra + 1j * sign * lambda_soc
                term_down = -t_Ta_intra - 1j * sign * lambda_soc
                H[i_Ta_A, nn] += term_up
                H[nn, i_Ta_A] += np.conj(term_up)
                H[i_Ta_A + N_sites, nn + N_sites] += term_down
                H[nn + N_sites, i_Ta_A + N_sites] += np.conj(term_down)

            nnn_B = [(get_ta_index(n1+1, n2, 1), -1), (get_ta_index(n1, n2+1, 1), 1), (get_ta_index(n1-1, n2+1, 1), -1)]
            for nn, sign in nnn_B:
                term_up = -t_Ta_intra + 1j * sign * lambda_soc
                term_down = -t_Ta_intra - 1j * sign * lambda_soc
                H[i_Ta_B, nn] += term_up
                H[nn, i_Ta_B] += np.conj(term_up)
                H[i_Ta_B + N_sites, nn + N_sites] += term_down
                H[nn + N_sites, i_Ta_B + N_sites] += np.conj(term_down)

            # ==========================================
            # BLOCK 2: COBALT TRIANGULAR SUPERLATTICE
            # ==========================================
            if (n1 - n2) % 3 == 0:
                i_Co = get_co_index(n1, n2)
                R_x[i_Co], R_y[i_Co] = (n1 * a1 + n2 * a2 + d_Co)[0], (n1 * a1 + n2 * a2 + d_Co)[1]

                # Accurate Bare Zeeman on Co Electrons
                H[i_Co, i_Co + N_sites] += 0.5 * (B_x - 1j * B_y)
                H[i_Co + N_sites, i_Co] += 0.5 * (B_x + 1j * B_y)

                neighbors_Co = [
                    get_co_index(n1+1, n2+1), get_co_index(n1-1, n2-1),
                    get_co_index(n1-1, n2+2), get_co_index(n1+1, n2-2),
                    get_co_index(n1+2, n2-1), get_co_index(n1-2, n2+1)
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

                # MAGNETIC FIELD CANTING: Local spins align with the B-field
                Sx += chi_Co * B_x
                Sy += chi_Co * B_y
                S_norm = np.sqrt(Sx**2 + Sy**2 + Sz**2)
                Sx /= S_norm
                Sy /= S_norm
                Sz /= S_norm

                H[i_Co, i_Co] += -J_Co * Sz - mu_Co
                H[i_Co + N_sites, i_Co + N_sites] += J_Co * Sz - mu_Co
                H[i_Co, i_Co + N_sites] += -J_Co * (Sx - 1j * Sy)
                H[i_Co + N_sites, i_Co] += -J_Co * (Sx + 1j * Sy)

                # ==========================================
                # BLOCK 3: CO-TA KINETIC & KONDO COUPLING
                # ==========================================
                neighbors_Ta = [
                    get_ta_index(n1, n2, 0), get_ta_index(n1-1, n2+1, 0), get_ta_index(n1, n2+1, 0),
                    get_ta_index(n1, n2, 1), get_ta_index(n1-1, n2, 1), get_ta_index(n1-1, n2+1, 1)
                ]
                for nn_Ta in neighbors_Ta:
                    # Interlayer Kinetic Hopping (V_CoTa)
                    H[i_Co, nn_Ta] += -V_CoTa
                    H[nn_Ta, i_Co] += -V_CoTa
                    H[i_Co + N_sites, nn_Ta + N_sites] += -V_CoTa
                    H[nn_Ta + N_sites, i_Co + N_sites] += -V_CoTa

                    # Interlayer Kondo Scattering (J_CoTa)
                    H[nn_Ta, nn_Ta] += -J_CoTa * Sz
                    H[nn_Ta + N_sites, nn_Ta + N_sites] += J_CoTa * Sz
                    H[nn_Ta, nn_Ta + N_sites] += -J_CoTa * (Sx - 1j * Sy)
                    H[nn_Ta + N_sites, nn_Ta] += -J_CoTa * (Sx + 1j * Sy)

    # --- 2. Diagonalize ---
    print(f"[{spin_order}] Diagonalizing {N_states}x{N_states} Coupled Hamiltonian...")
    evals, evecs = eigh(H)

    # --- 3. Parallelized Spectral Weight ---
    print(f"[{spin_order}] Calculating ARPES Spectral Weight...")
    kx_vals = np.linspace(-5, 5, k_res)
    ky_vals = np.linspace(-5, 5, k_res)
    KX, KY = np.meshgrid(kx_vals, ky_vals)
    KX_flat, KY_flat = KX.flatten(), KY.flatten()

    valid_indices = np.where(np.abs(evals) < 5 * eta)[0]

    def compute_k_weight(idx):
        E_n = evals[idx]
        psi_n = evecs[:, idx]
        lorentzian = (eta / np.pi) / (E_n ** 2 + eta ** 2)

        psi_k_up = np.zeros_like(KX_flat, dtype=np.complex128)
        psi_k_down = np.zeros_like(KX_flat, dtype=np.complex128)

        for j in range(N_sites):
            if j < N_Ta_sites:
                sublattice = j % 2
                escape_factor = 1.0 if sublattice == 0 else 0.1
            else:
                escape_factor = 0.5

            phase = KX_flat * R_x[j] + KY_flat * R_y[j]
            exp_phase = np.exp(-1j * phase) * escape_factor

            psi_k_up += psi_n[j] * exp_phase
            psi_k_down += psi_n[j + N_sites] * exp_phase

        weight_up = np.abs(psi_k_up) ** 2 * lorentzian
        weight_down = np.abs(psi_k_down) ** 2 * lorentzian
        return weight_up + weight_down, weight_up - weight_down

    A_flat = np.zeros_like(KX_flat)
    S_flat = np.zeros_like(KX_flat)

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = executor.map(compute_k_weight, valid_indices)
        for w_tot, s_z in results:
            A_flat += w_tot
            S_flat += s_z

    A_k = A_flat.reshape(k_res, k_res)
    S_k = S_flat.reshape(k_res, k_res)

    mask = A_k > np.max(A_k) * 0.1
    Spin_Pol = np.zeros_like(S_k)
    Spin_Pol[mask] = S_k[mask] / A_k[mask]

    # --- 4. Plotting ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    im1 = ax1.pcolormesh(KX, KY, A_k, shading='auto', cmap='magma')
    ax1.set_title(f'Coupled Spectral Weight | {spin_order} | B={B_field_Tesla}T')
    ax1.set_aspect('equal')
    fig.colorbar(im1, ax=ax1)

    im2 = ax2.pcolormesh(KX, KY, Spin_Pol, shading='auto', cmap='coolwarm', vmin=-1, vmax=1)
    ax2.set_title(f'Spin-Valley Locking ($S_z$) | {spin_order}')
    ax2.set_aspect('equal')
    fig.colorbar(im2, ax=ax2, label='$S_z$ Polarization')

    plt.savefig(image_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[{spin_order}] Graph successfully saved to: {image_save_path.resolve()}\n")