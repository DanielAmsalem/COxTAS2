import os
import datetime
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from pathlib import Path

# --- Setup SLURM Worker and Thread Allocation ---
ratio = 10 / 9
os.environ["OPENBLAS_NUM_THREADS"] = str(int(ratio))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

total_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 100))
num_workers = int(total_cpus / ratio)
print(f"worker number set to {num_workers} ; for {total_cpus} cpus", flush=True)

# --- Setup Output Directories ---
output_dir = Path("JointModel_Transport_Theta_StrongCoupling")
output_dir.mkdir(parents=True, exist_ok=True)

checkpoint_dir = output_dir / "checkpointing"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

run_name_0 = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# --- Global Lattice Parameters ---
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
t2_Ta_intra = 0.05 * t_Ta_intra  # NNN Hopping
t3_Ta_intra = 0.15 * t_Ta_intra  # NNNN Hopping (Circularizer)
t_Ta_inter = 0.065
lambda_soc = 0.2
mu_Ta = 2.5 * t_Ta_intra

# --- Cobalt (Co) Parameters ---
t_Co = -0.062 * t_Ta_intra
J_Co = 0.04 * t_Ta_intra
mu_Co = 2.545 * t_Co

# --- Coupling Parameters ---
V_CoTa = 0.1 * t_Ta_intra  # Retained from ARPES to keep Star of David intact

# --- Transport & Field Parameters ---
eta = 0.05
g_mu_B_eV = 0.00011576
chi_Co = 100.0

# --- Lattice vectors ---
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


def add_directed_hop(H_mat, Vx_mat, Vy_mat, i, j, val, dx, dy):
    """Adds hopping to Hamiltonian and strictly tracks spatial distance for velocity."""
    H_mat[i, j] += val
    Vx_mat[i, j] += 1j * val * dx
    Vy_mat[i, j] += 1j * val * dy


# --- Experiment Loops ---
J_mults = [10, 14]
B_fixed_vals = [0.0, 1.0, 5.0, 10.0]
theta_vals = np.linspace(0, 2 * np.pi, num=50)
spin_orders = ["tetrahedral", "stripe", "120"]

for J_mult in J_mults:
    J_CoTa_current = J_mult * J_Co
    print(f"\n{'=' * 70}\nSTARTING STRONG COUPLING J = {J_mult} * J_Co\n{'=' * 70}", flush=True)

    results_rho = {B_val: {so: [] for so in spin_orders} for B_val in B_fixed_vals}
    results_sxy = {B_val: {so: [] for so in spin_orders} for B_val in B_fixed_vals}

    for B_val in B_fixed_vals:
        print(f"\n--- Sweeping Angles for B = {B_val} T ---", flush=True)

        for spin_order in spin_orders:

            # Updated unique checkpoint mechanism
            checkpoint_file = checkpoint_dir / f"checkpoint_trans_{spin_order}_B{B_val}_J{J_mult}.csv"
            completed_thetas = []
            completed_rhos = []
            completed_sxys = []

            if checkpoint_file.exists():
                with open(checkpoint_file, "r") as f:
                    lines = f.readlines()[1:]
                    for line in lines:
                        parts = line.strip().split(',')
                        if len(parts) == 4:
                            completed_thetas.append(float(parts[0]))
                            completed_sxys.append(float(parts[2]))
                            completed_rhos.append(float(parts[3]))
                print(f"[{spin_order}] Loaded {len(completed_thetas)} checkpointed angles.", flush=True)
            else:
                with open(checkpoint_file, "w") as f:
                    f.write("Theta_rad,sigma_xx_e2h,sigma_xy_e2h,rho_xx_h_e2\n")

            rho_history = []
            sxy_history = []

            for theta in theta_vals:
                is_completed = False
                for i, ct in enumerate(completed_thetas):
                    if abs(ct - theta) < 1e-5:
                        rho_history.append(completed_rhos[i])
                        sxy_history.append(completed_sxys[i])
                        is_completed = True
                        break

                if is_completed:
                    continue

                B_x = B_val * np.cos(theta) * g_mu_B_eV
                B_y = B_val * np.sin(theta) * g_mu_B_eV

                H = np.zeros((N_states, N_states), dtype=np.complex128)
                Vx = np.zeros((N_states, N_states), dtype=np.complex128)
                Vy = np.zeros((N_states, N_states), dtype=np.complex128)

                for n1 in range(L):
                    for n2 in range(L):
                        i_Ta_A = get_ta_index(n1, n2, 0)
                        i_Ta_B = get_ta_index(n1, n2, 1)

                        # BLOCK 1: TANTALUM ONSITE & ZEEMAN
                        H[i_Ta_A, i_Ta_A] += -mu_Ta
                        H[i_Ta_B, i_Ta_B] += -mu_Ta
                        H[i_Ta_A + N_sites, i_Ta_A + N_sites] += -mu_Ta
                        H[i_Ta_B + N_sites, i_Ta_B + N_sites] += -mu_Ta

                        H[i_Ta_A, i_Ta_A + N_sites] += 0.5 * (B_x - 1j * B_y)
                        H[i_Ta_A + N_sites, i_Ta_A] += 0.5 * (B_x + 1j * B_y)
                        H[i_Ta_B, i_Ta_B + N_sites] += 0.5 * (B_x - 1j * B_y)
                        H[i_Ta_B + N_sites, i_Ta_B] += 0.5 * (B_x + 1j * B_y)

                        # Inter-layer Ta-Ta
                        for dn1, dn2 in [(0, 0), (-1, 0), (0, -1)]:
                            nb = get_ta_index(n1 + dn1, n2 + dn2, 1)
                            dr = dn1 * a1 + dn2 * a2 + d_Ta_B - d_Ta_A
                            add_directed_hop(H, Vx, Vy, i_Ta_A, nb, -t_Ta_inter, dr[0], dr[1])
                            add_directed_hop(H, Vx, Vy, nb, i_Ta_A, -t_Ta_inter, -dr[0], -dr[1])
                            add_directed_hop(H, Vx, Vy, i_Ta_A + N_sites, nb + N_sites, -t_Ta_inter, dr[0], dr[1])
                            add_directed_hop(H, Vx, Vy, nb + N_sites, i_Ta_A + N_sites, -t_Ta_inter, -dr[0], -dr[1])

                        # Intra-layer Ta A (t1, t2, t3)
                        for (dn1, dn2), sign in [((1, 0), 1), ((0, 1), -1), ((-1, 1), 1)]:
                            nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                            dr = dn1 * a1 + dn2 * a2
                            term_up = -t_Ta_intra + 1j * sign * lambda_soc
                            term_down = -t_Ta_intra - 1j * sign * lambda_soc
                            add_directed_hop(H, Vx, Vy, i_Ta_A, nn, term_up, dr[0], dr[1])
                            add_directed_hop(H, Vx, Vy, nn, i_Ta_A, np.conj(term_up), -dr[0], -dr[1])
                            add_directed_hop(H, Vx, Vy, i_Ta_A + N_sites, nn + N_sites, term_down, dr[0], dr[1])
                            add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_A + N_sites, np.conj(term_down), -dr[0],
                                             -dr[1])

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

                        # Intra-layer Ta B (t1, t2, t3)
                        for (dn1, dn2), sign in [((1, 0), -1), ((0, 1), 1), ((-1, 1), -1)]:
                            nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                            dr = dn1 * a1 + dn2 * a2
                            term_up = -t_Ta_intra + 1j * sign * lambda_soc
                            term_down = -t_Ta_intra - 1j * sign * lambda_soc
                            add_directed_hop(H, Vx, Vy, i_Ta_B, nn, term_up, dr[0], dr[1])
                            add_directed_hop(H, Vx, Vy, nn, i_Ta_B, np.conj(term_up), -dr[0], -dr[1])
                            add_directed_hop(H, Vx, Vy, i_Ta_B + N_sites, nn + N_sites, term_down, dr[0], dr[1])
                            add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_B + N_sites, np.conj(term_down), -dr[0],
                                             -dr[1])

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

                        # BLOCK 2: COBALT TRIANGULAR SUPERLATTICE
                        if (n1 - n2) % 3 == 0:
                            i_Co = get_co_index(n1, n2)

                            H[i_Co, i_Co + N_sites] += 0.5 * (B_x - 1j * B_y)
                            H[i_Co + N_sites, i_Co] += 0.5 * (B_x + 1j * B_y)

                            neighbors_Co = [(1, 1), (-1, -1), (-1, 2), (1, -2), (2, -1), (-2, 1)]
                            for dn1, dn2 in neighbors_Co:
                                nn_Co = get_co_index(n1 + dn1, n2 + dn2)
                                dr = dn1 * a1 + dn2 * a2
                                # Only do forward direction strictly to prevent double counting because we loop over all 6!
                                add_directed_hop(H, Vx, Vy, i_Co, nn_Co, -t_Co, dr[0], dr[1])
                                add_directed_hop(H, Vx, Vy, i_Co + N_sites, nn_Co + N_sites, -t_Co, dr[0], dr[1])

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

                            # Canting Response
                            Sx += chi_Co * B_x
                            Sy += chi_Co * B_y
                            norm = np.sqrt(Sx ** 2 + Sy ** 2 + Sz ** 2)
                            Sx, Sy, Sz = Sx / norm, Sy / norm, Sz / norm

                            H[i_Co, i_Co] += -J_Co * Sz - mu_Co
                            H[i_Co + N_sites, i_Co + N_sites] += J_Co * Sz - mu_Co
                            H[i_Co, i_Co + N_sites] += -J_Co * (Sx - 1j * Sy)
                            H[i_Co + N_sites, i_Co] += -J_Co * (Sx + 1j * Sy)

                            # BLOCK 3: CO-TA KINETIC & KONDO COUPLING
                            neighbors_Ta_Co = [
                                (0, 0, 0), (-1, 1, 0), (0, 1, 0),
                                (0, 0, 1), (-1, 0, 1), (-1, 1, 1)
                            ]
                            for dn1, dn2, sub in neighbors_Ta_Co:
                                nn_Ta = get_ta_index(n1 + dn1, n2 + dn2, sub)
                                d_sub = d_Ta_A if sub == 0 else d_Ta_B
                                dr = dn1 * a1 + dn2 * a2 + d_sub - d_Co

                                add_directed_hop(H, Vx, Vy, i_Co, nn_Ta, -V_CoTa, dr[0], dr[1])
                                add_directed_hop(H, Vx, Vy, nn_Ta, i_Co, -V_CoTa, -dr[0], -dr[1])
                                add_directed_hop(H, Vx, Vy, i_Co + N_sites, nn_Ta + N_sites, -V_CoTa, dr[0], dr[1])
                                add_directed_hop(H, Vx, Vy, nn_Ta + N_sites, i_Co + N_sites, -V_CoTa, -dr[0], -dr[1])

                                # Massive localized exchange interaction mapped to itinerant electrons
                                H[nn_Ta, nn_Ta] += -J_CoTa_current * Sz
                                H[nn_Ta + N_sites, nn_Ta + N_sites] += J_CoTa_current * Sz
                                H[nn_Ta, nn_Ta + N_sites] += -J_CoTa_current * (Sx - 1j * Sy)
                                H[nn_Ta + N_sites, nn_Ta] += -J_CoTa_current * (Sx + 1j * Sy)

                # 4. Diagonalize
                evals, evecs = eigh(H)
                Vx_eig = evecs.conj().T @ Vx @ evecs
                Vy_eig = evecs.conj().T @ Vy @ evecs

                # --- Kubo Sums ---
                occ = evals < 0
                unocc = evals >= 0
                E_occ = evals[occ]
                E_unocc = evals[unocc]

                # Transverse (sigma_xy)
                Vx_nm = Vx_eig[np.ix_(occ, unocc)]
                Vy_mn = Vy_eig[np.ix_(unocc, occ)]
                dE = E_occ[:, None] - E_unocc[None, :]
                denom = dE ** 2 + eta ** 2
                num = np.imag(Vx_nm * Vy_mn.T)
                sigma_xy_sum = -2.0 * np.sum(num / denom)
                sigma_xy_val = (2.0 * np.pi / A_sys) * sigma_xy_sum

                # Longitudinal (sigma_xx)
                A_n = eta / (evals ** 2 + eta ** 2)
                Vx_squared = np.abs(Vx_eig) ** 2
                A_n_A_m = np.outer(A_n, A_n)
                sigma_xx_sum = np.sum(Vx_squared * A_n_A_m)
                sigma_xx_val = (2.0 / A_sys) * sigma_xx_sum

                # Tensor Inversion for Long. Resistivity
                rho_xx_val = sigma_xx_val / (sigma_xx_val ** 2 + sigma_xy_val ** 2)

                print(f"[{spin_order}] Theta={theta:.2f} | rho_xx={rho_xx_val:.4f} | s_xy={sigma_xy_val:.4f}",
                      flush=True)

                with open(checkpoint_file, "a") as f:
                    f.write(f"{theta:.6f},{sigma_xx_val:.6f},{sigma_xy_val:.6f},{rho_xx_val:.6f}\n")

                rho_history.append(rho_xx_val)
                sxy_history.append(sigma_xy_val)

            results_rho[B_val][spin_order] = rho_history
            results_sxy[B_val][spin_order] = sxy_history

    # --- Generate Master Plots for the current J_mult ---
    colors = {"tetrahedral": "blue", "stripe": "green", "120": "red"}
    markers = {"tetrahedral": "o", "stripe": "s", "120": "^"}

    # 1. Master Rho_xx Plot
    plt.figure(figsize=(14, 10))
    for idx, B_val in enumerate(B_fixed_vals):
        ax = plt.subplot(2, 2, idx + 1)
        for spin_order in spin_orders:
            if len(results_rho[B_val][spin_order]) == len(theta_vals):
                ax.plot(theta_vals, results_rho[B_val][spin_order],
                        label=f"{spin_order.capitalize()}",
                        color=colors[spin_order], marker=markers[spin_order],
                        markersize=4, linewidth=1.5)
        ax.set_title(f"B = {B_val} T", fontsize=12, fontweight='bold')
        ax.set_xlabel(r"In-Plane Angle $\theta$ (rad)", fontsize=10)
        ax.set_ylabel(r"$\rho_{xx}$ ($h/e^2$)", fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.7)
        if idx == 0:
            ax.legend(loc='best')
    plt.suptitle(r"$\rho_{xx}$ vs In-Plane Magnetic Field Angle $\theta$ | $J_{CoTa}$ = " + f"{J_mult} J_Co",
                 fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_dir / f"Master_Rho_vs_Theta_J{J_mult}_{run_name_0}.png", dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Master Sigma_xy Plot
    plt.figure(figsize=(14, 10))
    for idx, B_val in enumerate(B_fixed_vals):
        ax = plt.subplot(2, 2, idx + 1)
        for spin_order in spin_orders:
            if len(results_sxy[B_val][spin_order]) == len(theta_vals):
                ax.plot(theta_vals, results_sxy[B_val][spin_order],
                        label=f"{spin_order.capitalize()}",
                        color=colors[spin_order], marker=markers[spin_order],
                        markersize=4, linewidth=1.5)
        ax.set_title(f"B = {B_val} T", fontsize=12, fontweight='bold')
        ax.set_xlabel(r"In-Plane Angle $\theta$ (rad)", fontsize=10)
        ax.set_ylabel(r"$\sigma_{xy}$ ($e^2/h$)", fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.7)
        if idx == 0:
            ax.legend(loc='best')
    plt.suptitle(r"$\sigma_{xy}$ vs In-Plane Magnetic Field Angle $\theta$ | $J_{CoTa}$ = " + f"{J_mult} J_Co",
                 fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_dir / f"Master_Sxy_vs_Theta_J{J_mult}_{run_name_0}.png", dpi=300, bbox_inches='tight')
    plt.close()

print("\nAll calculations and plotting complete!")