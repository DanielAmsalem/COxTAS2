import os
import datetime
import numpy as np

# --- Setup SLURM Worker and Thread Allocation ---
# CRITICAL: Thread limits must be set BEFORE importing scipy
ratio = 10 / 9
os.environ["OPENBLAS_NUM_THREADS"] = str(int(ratio))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# Defaults to 100 CPUs if the SLURM environment variable is not found
total_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 100))
num_workers = int(total_cpus / ratio)
print(f"worker number set to {num_workers} ; for {total_cpus} cpus", flush=True)

import matplotlib.pyplot as plt
from scipy.linalg import eigh
import concurrent.futures
from pathlib import Path

# --- Setup Output Directory and Run Name ---
output_dir = Path("Co3rd_Ta_S2")
output_dir.mkdir(parents=True, exist_ok=True)

run_name_0 = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# --- Parameters ---
L = 24  # Lattice size (L x L) -> N = 576 sites
N = L * L
t = 1.0  # Hopping parameter
J = 0.5 * t  # Kondo coupling strength (J > 0)
mu = 2.0 * t  # Chemical potential (3/4 filling bare band)
eta = 0.05  # Spectral broadening
k_res = 400  # Expanded momentum grid resolution
show_bz = True  # Toggle to sketch the 1st Brillouin Zone boundary

# Magnetic Order Selection: 'tetrahedral' (1c), 'stripe' (1b), '120' (1a)
for spin_order in ["tetrahedral","stripe","120"]:
    run_name = spin_order + "_" + run_name_0
    image_save_path = output_dir / f"kondo_FS_{run_name}.png"
    param_save_path = output_dir / f"kondo_FS_{run_name}.txt"
    # --- 0. Save Run Parameters to .txt File ---
    with open(param_save_path, "w") as f:
        f.write(f"Run Date/Time: {datetime.datetime.now()}\n")
        f.write("-" * 30 + "\n")
        f.write(f"Lattice Size (L): {L}\n")
        f.write(f"Total Sites (N): {N}\n")
        f.write(f"Hopping (t): {t}\n")
        f.write(f"Kondo Coupling (J): {J}\n")
        f.write(f"Spin Order: {spin_order}\n")
        f.write(f"Chemical Potential (mu): {mu}\n")
        f.write(f"Spectral Broadening (eta): {eta}\n")
        f.write(f"k-space Resolution (k_res): {k_res}\n")
        f.write(f"Allocated CPUs: {total_cpus}\n")
        f.write(f"Concurrent Workers: {num_workers}\n")

    # Triangular lattice primitive vectors
    a1 = np.array([1.0, 0.0])
    a2 = np.array([0.5, np.sqrt(3.0) / 2.0])

    # --- 1 & 2. Build the Real-Space 2Nx2N Spinor Hamiltonian ---
    H = np.zeros((2 * N, 2 * N), dtype=np.complex128)
    R_x = np.zeros(N)
    R_y = np.zeros(N)


    def get_index(n1, n2):
        return (n1 % L) * L + (n2 % L)


    for n1 in range(L):
        for n2 in range(L):
            i = get_index(n1, n2)
            r = n1 * a1 + n2 * a2
            R_x[i], R_y[i] = r[0], r[1]

            # --- Hopping (Spin Conserving) ---
            neighbors = [(n1 + 1, n2), (n1 - 1, n2), (n1, n2 + 1),
                         (n1, n2 - 1), (n1 + 1, n2 - 1), (n1 - 1, n2 + 1)]
            for nn1, nn2 in neighbors:
                j = get_index(nn1, nn2)
                H[i, j] = -t  # Up hops to Up
                H[i + N, j + N] = -t  # Down hops to Down

            # --- Local Magnetic Moments (Classical S_j) ---
            if spin_order == '120':
                angle = (2.0 * np.pi / 3.0) * (2 * n1 + n2)
                Sx, Sy, Sz = np.cos(angle), np.sin(angle), 0.0

            elif spin_order == 'stripe':
                Sx, Sy, Sz = 0.0, 0.0, (-1) ** n1

            elif spin_order == 'tetrahedral':
                Sx = (-1) ** n1 / np.sqrt(3)
                Sy = (-1) ** n2 / np.sqrt(3)
                Sz = (-1) ** (n1 + n2) / np.sqrt(3)

            # --- Kondo Interaction AND Chemical Potential ---
            # mu is subtracted from the diagonal so the Fermi level is exactly at E=0
            H[i, i] += -J * Sz - mu  # Up-Up
            H[i + N, i + N] += J * Sz - mu  # Down-Down
            H[i, i + N] += -J * (Sx - 1j * Sy)  # Up-Down
            H[i + N, i] += -J * (Sx + 1j * Sy)  # Down-Up

    # --- 3. Diagonalize ---
    print(f"Diagonalizing {2 * N}x{2 * N} Spinor Hamiltonian...")
    evals, evecs = eigh(H)

    # --- 4. Parallelized Spectral Weight Calculation ---
    print(f"Calculating Spectral Weight using {num_workers} workers...")
    kx_vals = np.linspace(-8, 8, k_res)
    ky_vals = np.linspace(-8, 8, k_res)
    KX, KY = np.meshgrid(kx_vals, ky_vals)
    KX_flat, KY_flat = KX.flatten(), KY.flatten()

    # Because mu is embedded in the Hamiltonian, the Fermi level is 0
    valid_indices = np.where(np.abs(evals) < 5 * eta)[0]


    def compute_k_weight(idx):
        E_n = evals[idx]
        psi_n = evecs[:, idx]

        # Lorentzian is now centered around E=0
        lorentzian = (eta / np.pi) / (E_n ** 2 + eta ** 2)

        psi_k_up = np.zeros_like(KX_flat, dtype=np.complex128)
        psi_k_down = np.zeros_like(KX_flat, dtype=np.complex128)

        for j in range(N):
            phase = KX_flat * R_x[j] + KY_flat * R_y[j]
            exp_phase = np.exp(-1j * phase)
            psi_k_up += psi_n[j] * exp_phase  # Indices 0 to N-1
            psi_k_down += psi_n[j + N] * exp_phase  # Indices N to 2N-1

        weight = (np.abs(psi_k_up) ** 2 + np.abs(psi_k_down) ** 2)
        return weight * lorentzian


    A_flat = np.zeros_like(KX_flat)

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = executor.map(compute_k_weight, valid_indices)
        for res in results:
            A_flat += res

    A_k = A_flat.reshape(k_res, k_res)

    # --- 5. Plotting and Saving ---
    plt.figure(figsize=(10, 10))
    plt.pcolormesh(KX, KY, A_k, shading='auto', cmap='magma')

    if show_bz:
        K_x = 4 * np.pi / 3
        K_y = 2 * np.pi / np.sqrt(3)
        bz_x = [K_x, K_x / 2, -K_x / 2, -K_x, -K_x / 2, K_x / 2, K_x]
        bz_y = [0, K_y, K_y, 0, -K_y, -K_y, 0]
        plt.plot(bz_x, bz_y, color='red', linewidth=2.5, linestyle='--', label='1st Brillouin Zone')
        plt.legend(loc='upper right')

    plt.title(f'Kondo FS | Order: {spin_order} | μ = {mu / t}t | J = {J / t}t')
    plt.xlabel('$k_x a$')
    plt.ylabel('$k_y a$')
    plt.gca().set_aspect('equal')

    plt.savefig(image_save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"{spin_order} graph successfully saved to: {image_save_path.resolve()}")
    print(f"run parameters saved to: {param_save_path.resolve()}")