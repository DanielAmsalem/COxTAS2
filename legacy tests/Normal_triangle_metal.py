import os
import datetime

# --- Setup SLURM Worker and Thread Allocation ---
# CRITICAL: Thread limits must be set BEFORE importing numpy/scipy
ratio = 10 / 9
os.environ["OPENBLAS_NUM_THREADS"] = str(int(ratio))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# Defaults to 100 CPUs if the SLURM environment variable is not found
total_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 100))
num_workers = int(total_cpus / ratio)
print(f"worker number set to {num_workers} ; for {total_cpus} cpus", flush=True)

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
import concurrent.futures
from pathlib import Path

# --- Setup Output Directory and Run Name ---
output_dir = Path("Co3rd_Ta_S2")
output_dir.mkdir(parents=True, exist_ok=True)

run_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
image_save_path = output_dir / f"bare_hexagonal_FS_extended_{run_name}.png"
param_save_path = output_dir / f"bare_hexagonal_FS_extended_{run_name}.txt"

# --- Parameters ---
L = 24  # Lattice size (L x L) -> N = 576 sites
N = L * L
t = 1.0  # Hopping parameter
mu = 2.0 * t  # Chemical potential exactly at 3/4 filling for perfect nesting
eta = 0.05  # Spectral broadening
k_res = 400  # Expanded momentum grid resolution
show_bz = True  # Toggle to sketch the 1st Brillouin Zone boundary

# --- 0. Save Run Parameters to .txt File ---
with open(param_save_path, "w") as f:
    f.write(f"Run Date/Time: {datetime.datetime.now()}\n")
    f.write("-" * 30 + "\n")
    f.write(f"Lattice Size (L): {L}\n")
    f.write(f"Total Sites (N): {N}\n")
    f.write(f"Hopping (t): {t}\n")
    f.write(f"Chemical Potential (mu): {mu}\n")
    f.write(f"Spectral Broadening (eta): {eta}\n")
    f.write(f"k-space Resolution (k_res): {k_res}\n")
    f.write(f"Allocated CPUs: {total_cpus}\n")
    f.write(f"Concurrent Workers: {num_workers}\n")
    f.write(f"Show BZ: {show_bz}\n")

# Triangular lattice primitive vectors
a1 = np.array([1.0, 0.0])
a2 = np.array([0.5, np.sqrt(3.0) / 2.0])

# --- 1. Build the Real-Space Hopping Hamiltonian ---
H = np.zeros((N, N))
R_x = np.zeros(N)
R_y = np.zeros(N)


def get_index(n1, n2):
    return (n1 % L) * L + (n2 % L)


for n1 in range(L):
    for n2 in range(L):
        i = get_index(n1, n2)
        r = n1 * a1 + n2 * a2
        R_x[i], R_y[i] = r[0], r[1]

        # 6 Nearest Neighbors
        neighbors = [(n1 + 1, n2), (n1 - 1, n2), (n1, n2 + 1),
                     (n1, n2 - 1), (n1 + 1, n2 - 1), (n1 - 1, n2 + 1)]
        for nn1, nn2 in neighbors:
            j = get_index(nn1, nn2)
            H[i, j] = -t

# --- 2. Diagonalize ---
print(f"Diagonalizing {N}x{N} bare Hamiltonian...")
evals, evecs = eigh(H)

# --- 3. Parallelized Spectral Weight Calculation ---
print(f"Calculating Spectral Weight using {num_workers} workers...")
kx_vals = np.linspace(-8, 8, k_res)
ky_vals = np.linspace(-8, 8, k_res)
KX, KY = np.meshgrid(kx_vals, ky_vals)
KX_flat, KY_flat = KX.flatten(), KY.flatten()

valid_indices = np.where(np.abs(evals - mu) < 5 * eta)[0]


def compute_k_weight(idx):
    E_n = evals[idx]
    psi_n = evecs[:, idx]
    lorentzian = (eta / np.pi) / ((mu - E_n) ** 2 + eta ** 2)

    # MEMORY OPTIMIZATION: Accumulate phase site-by-site
    # This prevents the creation of a massive O(N_kpoints x N_sites) matrix
    psi_k = np.zeros_like(KX_flat, dtype=np.complex128)
    for j in range(N):
        # Calculate phase for this specific lattice site across all k-points
        phase = KX_flat * R_x[j] + KY_flat * R_y[j]
        psi_k += psi_n[j] * np.exp(-1j * phase)

    return (np.abs(psi_k) ** 2) * lorentzian


A_flat = np.zeros_like(KX_flat)

# Distribute calculations across allocated CPUs dynamically
with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
    results = executor.map(compute_k_weight, valid_indices)
    for res in results:
        A_flat += res

A_k = A_flat.reshape(k_res, k_res)

# --- 4. Plotting and Saving ---
plt.figure(figsize=(10, 10))
plt.pcolormesh(KX, KY, A_k, shading='auto', cmap='magma')

if show_bz:
    # Define the 1st Brillouin Zone vertices for the triangular lattice
    K_x = 4 * np.pi / 3
    K_y = 2 * np.pi / np.sqrt(3)

    bz_x = [K_x, K_x / 2, -K_x / 2, -K_x, -K_x / 2, K_x / 2, K_x]
    bz_y = [0, K_y, K_y, 0, -K_y, -K_y, 0]

    # Overlay the BZ boundary in red
    plt.plot(bz_x, bz_y, color='red', linewidth=2.5, linestyle='--', label='1st Brillouin Zone')
    plt.legend(loc='upper right')

plt.title(f'Extended Triangular Lattice Fermi Surface (μ = {mu / t}t, 3/4 Filling)')
plt.xlabel('$k_x a$')
plt.ylabel('$k_y a$')
plt.gca().set_aspect('equal')

# Save the plot
plt.savefig(image_save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Graph successfully saved to: {image_save_path.resolve()}")
print(f"Run parameters saved to: {param_save_path.resolve()}")