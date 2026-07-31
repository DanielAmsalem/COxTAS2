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
output_dir = Path("TaS2_RealSpace")
output_dir.mkdir(parents=True, exist_ok=True)

run_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
image_save_path = output_dir / f"TaS2_Bilayer_Corrected_{run_name}.png"
param_save_path = output_dir / f"TaS2_Bilayer_Corrected_{run_name}.txt"

# --- Parameters ---
L = 32
N_cells = L * L
N_sites = 2 * N_cells  # Sublattice A (Layer 1) and B (Layer 2)
N_states = 2 * N_sites # Spin Up and Spin Down

# Corrected Physical Parameters for 2H Bilayer
t_intra = 1.0          # IN-PLANE Hopping (A-A and B-B)
t_inter = 0.065        # VERTICAL Inter-layer Hopping (A-B)
lambda_soc = 0.2       # Spin-Orbit Coupling strength
mu = 2.5 * t_intra     # Hole-doped to slice the K-valley pockets
eta = 0.05             # Spectral broadening
k_res = 300            # k-space resolution

# --- 0. Save Run Parameters ---
with open(param_save_path, "w") as f:
    f.write(f"Run Date/Time: {datetime.datetime.now()}\n")
    f.write("-" * 30 + "\n")
    f.write(f"Lattice Size (L): {L}\n")
    f.write(f"In-plane Hopping (t_intra): {t_intra}\n")
    f.write(f"Vertical Hopping (t_inter): {t_inter}\n")
    f.write(f"Spin-Orbit Coupling (lambda_soc): {lambda_soc}\n")
    f.write(f"Chemical Potential (mu): {mu}\n")
    f.write(f"Spectral Broadening (eta): {eta}\n")
    f.write(f"Allocated CPUs: {total_cpus}\n")

# Lattice vectors
a = 1.0
a1 = np.array([a, 0.0])
a2 = np.array([0.5 * a, np.sqrt(3.0) * a / 2.0])

# Basis vectors (Projected Honeycomb)
d_A = np.array([0.0, 0.0])
d_B = np.array([0.5 * a, a / (2.0 * np.sqrt(3.0))])

# --- 1. Build the Real-Space Bilayer Hamiltonian ---
H = np.zeros((N_states, N_states), dtype=np.complex128)
R_x = np.zeros(N_sites)
R_y = np.zeros(N_sites)

def get_site_index(n1, n2, sub):
    return ((n1 % L) * L + (n2 % L)) * 2 + sub

for n1 in range(L):
    for n2 in range(L):
        i_A = get_site_index(n1, n2, 0)
        i_B = get_site_index(n1, n2, 1)

        R_A = n1 * a1 + n2 * a2 + d_A
        R_B = n1 * a1 + n2 * a2 + d_B

        R_x[i_A], R_y[i_A] = R_A[0], R_A[1]
        R_x[i_B], R_y[i_B] = R_B[0], R_B[1]

        # 1. Chemical Potential (No Mass M!)
        H[i_A, i_A] += -mu
        H[i_B, i_B] += -mu
        H[i_A + N_sites, i_A + N_sites] += -mu
        H[i_B + N_sites, i_B + N_sites] += -mu

        # 2. Vertical Inter-layer Hopping (A to B)
        neighbors_B = [
            get_site_index(n1, n2, 1),
            get_site_index(n1 - 1, n2, 1),
            get_site_index(n1, n2 - 1, 1)
        ]
        for nb in neighbors_B:
            H[i_A, nb] += -t_inter
            H[nb, i_A] += -t_inter
            H[i_A + N_sites, nb + N_sites] += -t_inter
            H[nb + N_sites, i_A + N_sites] += -t_inter

        # 3. In-plane Intra-layer Hopping + SOC
        nnn_A = [
            (get_site_index(n1 + 1, n2, 0), 1),
            (get_site_index(n1, n2 + 1, 0), -1),
            (get_site_index(n1 - 1, n2 + 1, 0), 1)
        ]
        for nn, sign in nnn_A:
            term_up = -t_intra + 1j * sign * lambda_soc
            term_down = -t_intra - 1j * sign * lambda_soc
            H[i_A, nn] += term_up
            H[nn, i_A] += np.conj(term_up)
            H[i_A + N_sites, nn + N_sites] += term_down
            H[nn + N_sites, i_A + N_sites] += np.conj(term_down)

        nnn_B = [
            (get_site_index(n1 + 1, n2, 1), -1),
            (get_site_index(n1, n2 + 1, 1), 1),
            (get_site_index(n1 - 1, n2 + 1, 1), -1)
        ]
        for nn, sign in nnn_B:
            # SOC sign is reversed for Layer 2 due to 180-degree physical rotation
            term_up = -t_intra + 1j * sign * lambda_soc
            term_down = -t_intra - 1j * sign * lambda_soc
            H[i_B, nn] += term_up
            H[nn, i_B] += np.conj(term_up)
            H[i_B + N_sites, nn + N_sites] += term_down
            H[nn + N_sites, i_B + N_sites] += np.conj(term_down)

# --- 2. Diagonalize ---
print(f"Diagonalizing {N_states}x{N_states} Bilayer Spinor Hamiltonian...")
evals, evecs = eigh(H)

# --- 3. Parallelized Spectral Weight ---
print(f"Calculating Spin-ARPES using {num_workers} workers...")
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
        phase = KX_flat * R_x[j] + KY_flat * R_y[j]
        exp_phase = np.exp(-1j * phase)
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

# Normalize Spin Polarization
mask = A_k > np.max(A_k) * 0.1
Spin_Pol = np.zeros_like(S_k)
Spin_Pol[mask] = S_k[mask] / A_k[mask]

# --- 4. Plotting ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

im1 = ax1.pcolormesh(KX, KY, A_k, shading='auto', cmap='magma')
ax1.set_title(f'TaS2 Bilayer Spectral Weight')
ax1.set_aspect('equal')
fig.colorbar(im1, ax=ax1)

im2 = ax2.pcolormesh(KX, KY, Spin_Pol, shading='auto', cmap='coolwarm', vmin=-1, vmax=1)
ax2.set_title('TaS2 Spin-Valley Locking ($S_z$)')
ax2.set_aspect('equal')
fig.colorbar(im2, ax=ax2, label='$S_z$ Polarization')

plt.savefig(image_save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Graph successfully saved to: {image_save_path.resolve()}")