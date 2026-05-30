import os

# --- Setup SLURM Worker and Thread Allocation ---
ratio = 10 / 9
os.environ["OPENBLAS_NUM_THREADS"] = str(int(ratio))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

total_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 30))
num_workers = int(total_cpus / ratio)
print(f"worker number set to {num_workers} ; for {total_cpus} cpus", flush=True)

import datetime
import concurrent.futures
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# --- Setup Output Directory ---
output_dir = Path("TaS2_SpinValley")
output_dir.mkdir(parents=True, exist_ok=True)
run_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
save_path = output_dir / f"ARPES_SpinValley_{run_name}.png"

# --- Parameters (from the 2601.11798v1.pdf paper) ---
# Units: Energy in eV, Momentum in A^-1
m_star = 0.66  # Effective mass (in units of m_e)
Delta_SOC = 0.6  # SOC velocity/strength term (eV*A)
t_perp = 0.065  # Interlayer hopping (eV)
mu = 0.2  # Chemical potential to cut the Fermi surface
eta = 0.01  # Spectral broadening

# hbar^2 / 2m_e in eV*A^2 is approximately 3.81
kinetic_prefactor = 3.81 / m_star

# --- Define Matrices ---
# Basis: |Layer A, Spin Up>, |Layer A, Spin Down>, |Layer B, Spin Up>, |Layer B, Spin Down>
# tau represents Layer (A/B), sigma represents Spin (Up/Down)
I2 = np.eye(2)
sz = np.array([[1, 0], [0, -1]])
tz = np.array([[1, 0], [0, -1]])
tx = np.array([[0, 1], [1, 0]])

# Tensor products
T0_S0 = np.eye(4)
Tz_Sz = np.kron(tz, sz)
Tx_S0 = np.kron(tx, I2)
T0_Sz = np.kron(I2, sz)  # Used later to measure spin projection

# --- k-space Grid around K point ---
k_res = 300
k_vals = np.linspace(-0.25, 0.25, k_res)
KX, KY = np.meshgrid(k_vals, k_vals)
KX_flat, KY_flat = KX.flatten(), KY.flatten()


def compute_k_point(idx):
    kx = KX_flat[idx]
    ky = KY_flat[idx]
    k_mag = np.sqrt(kx ** 2 + ky ** 2)

    # The Spin-Valley k.p Hamiltonian
    # H = (hbar^2/2m*)k^2 (I_tau x I_sigma) + Delta_SOC*k (tau_z x sigma_z) + t_perp (tau_x x I_sigma)
    H = (kinetic_prefactor * k_mag ** 2 - mu) * T0_S0 + \
        (Delta_SOC * k_mag) * Tz_Sz + \
        t_perp * Tx_S0

    evals, evecs = np.linalg.eigh(H)

    weight = 0.0
    spin_z_proj = 0.0

    # Calculate ARPES spectral weight and spin expectation at E = 0 (Fermi level)
    for n in range(4):
        En = evals[n]
        lorentzian = (eta / np.pi) / (En ** 2 + eta ** 2)
        weight += lorentzian

        # Calculate <psi | Sz | psi> for this band
        psi = evecs[:, n]
        sz_exp = np.real(np.vdot(psi, T0_Sz @ psi))
        spin_z_proj += sz_exp * lorentzian

    # Average spin polarization for this k-point
    avg_spin = spin_z_proj / weight if weight > 1e-6 else 0
    return weight, avg_spin


# --- Execute in Parallel ---
print(f"Calculating Spin-Valley ARPES over {k_res}x{k_res} grid...")
weights_flat = np.zeros_like(KX_flat)
spins_flat = np.zeros_like(KX_flat)

with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
    results = executor.map(compute_k_point, range(len(KX_flat)))
    for idx, (w, s) in enumerate(results):
        weights_flat[idx] = w
        spins_flat[idx] = s

A_k = weights_flat.reshape(k_res, k_res)
S_k = spins_flat.reshape(k_res, k_res)

# --- Plotting ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Total Spectral Weight (Standard ARPES)
im1 = ax1.pcolormesh(KX, KY, A_k, shading='auto', cmap='magma')
ax1.set_title('Spectral Weight $A(\mathbf{k}, E_F)$')
ax1.set_xlabel('$k_x (\AA^{-1})$')
ax1.set_ylabel('$k_y (\AA^{-1})$')
ax1.set_aspect('equal')
fig.colorbar(im1, ax=ax1)

# Plot 2: Spin Polarization Map (Spin-ARPES)
# Filter out regions with no spectral weight to avoid noise in the spin plot
S_k_masked = np.ma.masked_where(A_k < np.max(A_k) * 0.1, S_k)
im2 = ax2.pcolormesh(KX, KY, S_k_masked, shading='auto', cmap='coolwarm', vmin=-1, vmax=1)
ax2.set_title('Spin Polarization $\langle S_z \\rangle$')
ax2.set_xlabel('$k_x (\AA^{-1})$')
ax2.set_ylabel('$k_y (\AA^{-1})$')
ax2.set_aspect('equal')
fig.colorbar(im2, ax=ax2, label='Spin Z')

plt.suptitle(f'2H-TaS2 Spin-Valley Locking near K-valley', fontsize=16)
plt.tight_layout()
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Plot saved to {save_path.resolve()}")