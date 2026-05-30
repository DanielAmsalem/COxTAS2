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
from pathlib import Path

# --- Setup Output Directories ---
output_dir = Path("JointModel_Coupled_Nematic_Hall_effect")
output_dir.mkdir(parents=True, exist_ok=True)

checkpoint_dir = Path("checkpointing")
checkpoint_dir.mkdir(parents=True, exist_ok=True)

run_name_0 = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# --- Global Lattice Parameters ---
L = 30
N_cells = L * L
N_Ta_sites = 2 * N_cells
N_Co_sites = N_cells // 3
N_sites = N_Ta_sites + N_Co_sites
N_states = 2 * N_sites

# --- Tantalum (TaS2) Parameters (Hamiltonian natively in eV) ---
t_Ta_intra = 0.7  # 0.7 eV
t_Ta_inter = 0.065  # 65 meV
lambda_soc = 0.2  # 200 meV
mu_Ta = 2.5 * t_Ta_intra

# --- Cobalt (Co) Parameters ---
t_Co = -0.062 * t_Ta_intra
J_Co = 0.04 * t_Ta_intra
mu_Co = 2.545 * t_Co

# --- Coupling Parameters ---
V_CoTa = 0.0 * t_Ta_intra  # Kinetic Hopping
J_CoTa = 1.0 * J_Co  # Interlayer Kondo Scattering

# --- Magnetic Field Scaling (in eV) ---
g_mu_B_eV = 0.00011576
B_vals = np.linspace(0, 5.0, num=50)  # Sweep from 0 to 5 Tesla
chi_Co = 100.0  # Giant Zeeman Susceptibility Amplifier

# --- Transport Parameters ---
eta = 0.05

# Lattice vectors
a = 1.0
a1 = np.array([a, 0.0])
a2 = np.array([0.5 * a, np.sqrt(3.0) * a / 2.0])

d_Ta_A = np.array([0.0, 0.0])
d_Ta_B = np.array([0.5 * a, a / (2.0 * np.sqrt(3.0))])
d_Co = np.array([0.0, a / np.sqrt(3.0)])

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


# Dictionary to hold final plot data
results_dict = {}

for spin_order in ["tetrahedral", "stripe", "120"]:
    print(f"\n{'=' * 50}\nStarting sweep for Spin Order: {spin_order}\n{'=' * 50}", flush=True)

    checkpoint_file = checkpoint_dir / f"checkpoint_sigmaxy_{spin_order}_{run_name_0}.csv"

    # Initialize Checkpoint File with Header
    with open(checkpoint_file, "w") as f:
        f.write("B_Tesla,sigma_xy_e2h\n")

    sigma_xy_history = []

    for B_field_Tesla in B_vals:
        B_x = B_field_Tesla * g_mu_B_eV
        B_y = 0.0

        # --- 1. Build the Coupled Real-Space Hamiltonian & Velocity Matrices ---
        H = np.zeros((N_states, N_states), dtype=np.complex128)
        Vx = np.zeros((N_states, N_states), dtype=np.complex128)
        Vy = np.zeros((N_states, N_states), dtype=np.complex128)


        def add_directed_hop(i, j, val, dx, dy):
            """Adds a directional kinetic hopping and simultaneously builds the velocity operators"""
            H[i, j] += val
            Vx[i, j] += 1j * val * dx
            Vy[i, j] += 1j * val * dy


        for n1 in range(L):
            for n2 in range(L):
                i_Ta_A = get_ta_index(n1, n2, 0)
                i_Ta_B = get_ta_index(n1, n2, 1)

                # ==========================================
                # BLOCK 1: TANTALUM BILAYER
                # ==========================================
                H[i_Ta_A, i_Ta_A] += -mu_Ta
                H[i_Ta_B, i_Ta_B] += -mu_Ta
                H[i_Ta_A + N_sites, i_Ta_A + N_sites] += -mu_Ta
                H[i_Ta_B + N_sites, i_Ta_B + N_sites] += -mu_Ta

                # Bare Zeeman on Ta
                H[i_Ta_A, i_Ta_A + N_sites] += 0.5 * (B_x - 1j * B_y)
                H[i_Ta_A + N_sites, i_Ta_A] += 0.5 * (B_x + 1j * B_y)
                H[i_Ta_B, i_Ta_B + N_sites] += 0.5 * (B_x - 1j * B_y)
                H[i_Ta_B + N_sites, i_Ta_B] += 0.5 * (B_x + 1j * B_y)

                # Vertical Inter-layer Hopping (A to B)
                for dn1, dn2 in [(0, 0), (-1, 0), (0, -1)]:
                    nb = get_ta_index(n1 + dn1, n2 + dn2, 1)
                    dr = dn1 * a1 + dn2 * a2 + d_Ta_B - d_Ta_A
                    add_directed_hop(i_Ta_A, nb, -t_Ta_inter, dr[0], dr[1])
                    add_directed_hop(nb, i_Ta_A, -t_Ta_inter, -dr[0], -dr[1])
                    add_directed_hop(i_Ta_A + N_sites, nb + N_sites, -t_Ta_inter, dr[0], dr[1])
                    add_directed_hop(nb + N_sites, i_Ta_A + N_sites, -t_Ta_inter, -dr[0], -dr[1])

                # Intra-layer Hopping (A to A)
                for (dn1, dn2), sign in [((1, 0), 1), ((0, 1), -1), ((-1, 1), 1)]:
                    nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                    dr = dn1 * a1 + dn2 * a2
                    term_up = -t_Ta_intra + 1j * sign * lambda_soc
                    term_down = -t_Ta_intra - 1j * sign * lambda_soc
                    add_directed_hop(i_Ta_A, nn, term_up, dr[0], dr[1])
                    add_directed_hop(nn, i_Ta_A, np.conj(term_up), -dr[0], -dr[1])
                    add_directed_hop(i_Ta_A + N_sites, nn + N_sites, term_down, dr[0], dr[1])
                    add_directed_hop(nn + N_sites, i_Ta_A + N_sites, np.conj(term_down), -dr[0], -dr[1])

                # Intra-layer Hopping (B to B)
                for (dn1, dn2), sign in [((1, 0), -1), ((0, 1), 1), ((-1, 1), -1)]:
                    nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                    dr = dn1 * a1 + dn2 * a2
                    term_up = -t_Ta_intra + 1j * sign * lambda_soc
                    term_down = -t_Ta_intra - 1j * sign * lambda_soc
                    add_directed_hop(i_Ta_B, nn, term_up, dr[0], dr[1])
                    add_directed_hop(nn, i_Ta_B, np.conj(term_up), -dr[0], -dr[1])
                    add_directed_hop(i_Ta_B + N_sites, nn + N_sites, term_down, dr[0], dr[1])
                    add_directed_hop(nn + N_sites, i_Ta_B + N_sites, np.conj(term_down), -dr[0], -dr[1])

                # ==========================================
                # BLOCK 2 & 3: COBALT SUPERLATTICE & COUPLING
                # ==========================================
                if (n1 - n2) % 3 == 0:
                    i_Co = get_co_index(n1, n2)

                    # Bare Zeeman on Co
                    H[i_Co, i_Co + N_sites] += 0.5 * (B_x - 1j * B_y)
                    H[i_Co + N_sites, i_Co] += 0.5 * (B_x + 1j * B_y)

                    # Co-Co Kinetic Hopping
                    for dn1, dn2 in [(1, 1), (-1, -1), (-1, 2), (1, -2), (2, -1), (-2, 1)]:
                        nn_Co = get_co_index(n1 + dn1, n2 + dn2)
                        dr = dn1 * a1 + dn2 * a2
                        add_directed_hop(i_Co, nn_Co, -t_Co, dr[0], dr[1])
                        add_directed_hop(i_Co + N_sites, nn_Co + N_sites, -t_Co, dr[0], dr[1])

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

                    # Magnetic Field Canting
                    Sx += chi_Co * B_x
                    Sy += chi_Co * B_y
                    S_norm = np.sqrt(Sx ** 2 + Sy ** 2 + Sz ** 2)
                    Sx /= S_norm
                    Sy /= S_norm
                    Sz /= S_norm

                    H[i_Co, i_Co] += -J_Co * Sz - mu_Co
                    H[i_Co + N_sites, i_Co + N_sites] += J_Co * Sz - mu_Co
                    H[i_Co, i_Co + N_sites] += -J_Co * (Sx - 1j * Sy)
                    H[i_Co + N_sites, i_Co] += -J_Co * (Sx + 1j * Sy)

                    # Co-Ta Coupling
                    for sub, dn1, dn2 in [(0, 0, 0), (0, -1, 1), (0, 0, 1), (1, 0, 0), (1, -1, 0), (1, -1, 1)]:
                        nn_Ta = get_ta_index(n1 + dn1, n2 + dn2, sub)
                        d_Ta_sub = d_Ta_A if sub == 0 else d_Ta_B
                        dr = dn1 * a1 + dn2 * a2 + d_Ta_sub - d_Co

                        # Interlayer Kinetic Hopping
                        add_directed_hop(i_Co, nn_Ta, -V_CoTa, dr[0], dr[1])
                        add_directed_hop(nn_Ta, i_Co, -V_CoTa, -dr[0], -dr[1])
                        add_directed_hop(i_Co + N_sites, nn_Ta + N_sites, -V_CoTa, dr[0], dr[1])
                        add_directed_hop(nn_Ta + N_sites, i_Co + N_sites, -V_CoTa, -dr[0], -dr[1])

                        # Interlayer Kondo Scattering (On-Site for Ta)
                        H[nn_Ta, nn_Ta] += -J_CoTa * Sz
                        H[nn_Ta + N_sites, nn_Ta + N_sites] += J_CoTa * Sz
                        H[nn_Ta, nn_Ta + N_sites] += -J_CoTa * (Sx - 1j * Sy)
                        H[nn_Ta + N_sites, nn_Ta] += -J_CoTa * (Sx + 1j * Sy)

        # --- 2. Diagonalize ---
        evals, evecs = eigh(H)

        # --- 3. Compute Kubo Formula for Hall Conductivity ---
        A_uc = np.sqrt(3.0) / 2.0 * (a ** 2)
        A_sys = N_cells * A_uc

        # Project Velocity Operators into the Eigenbasis
        Vx_eig = evecs.conj().T @ Vx @ evecs
        Vy_eig = evecs.conj().T @ Vy @ evecs

        # Mask occupied and unoccupied states (Fermi level is exactly at E=0)
        occ = evals < 0
        unocc = evals >= 0
        E_occ = evals[occ]
        E_unocc = evals[unocc]

        # Extract the nm and mn transition submatrices
        Vx_nm = Vx_eig[np.ix_(occ, unocc)]
        Vy_mn = Vy_eig[np.ix_(unocc, occ)]

        # Denominator (E_n - E_m)^2 + eta^2 using broadcasting
        dE = E_occ[:, None] - E_unocc[None, :]
        denom = dE ** 2 + eta ** 2

        # Numerator 2 * Im[ <n|Vx|m><m|Vy|n> ]
        num = np.imag(Vx_nm * Vy_mn)
        sigma_xy_sum = -2.0 * np.sum(num / denom)

        # Apply standard units: sigma_xy = (e^2 / h) * (2*pi / A_sys) * Sum
        sigma_xy_val = (2.0 * np.pi / A_sys) * sigma_xy_sum

        print(f"[{spin_order}] B = {B_field_Tesla:4.2f} T | sigma_xy = {sigma_xy_val:8.5f} e^2/h", flush=True)

        # --- 4. Append to Checkpoint ---
        with open(checkpoint_file, "a") as f:
            f.write(f"{B_field_Tesla:.6f},{sigma_xy_val:.6f}\n")

        sigma_xy_history.append(sigma_xy_val)

    # Store for final plot
    results_dict[spin_order] = sigma_xy_history

# --- 5. Generate Final Sigma_xy vs B Plot ---
plt.figure(figsize=(10, 6))

colors = {"tetrahedral": "blue", "stripe": "green", "120": "red"}
markers = {"tetrahedral": "o", "stripe": "s", "120": "^"}

for spin_order in ["tetrahedral", "stripe", "120"]:
    plt.plot(B_vals, results_dict[spin_order],
             label=f"{spin_order.capitalize()} Order",
             color=colors[spin_order],
             marker=markers[spin_order],
             markersize=4,
             linewidth=1.5)

plt.xlabel("In-Plane Magnetic Field $B_x$ (Tesla)", fontsize=12, fontweight='bold')
plt.ylabel("Anomalous Hall Conductivity $\\sigma_{xy}$ ($e^2/h$)", fontsize=12, fontweight='bold')
plt.title("Spontaneous Hall Effect vs. Magnetic Field\n$Co_{1/3}TaS_2$ Coupled Model", fontsize=14, fontweight='bold')
plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
plt.legend(loc='best', fontsize=11)
plt.grid(True, linestyle=':', alpha=0.7)

plot_save_path = output_dir / f"Sigma_xy_vs_B_{run_name_0}.png"
plt.savefig(plot_save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\nComplete! Final plot saved to: {plot_save_path.resolve()}")