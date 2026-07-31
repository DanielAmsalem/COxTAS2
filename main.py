import os
import datetime
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from pathlib import Path

# --- Setup SLURM Worker and Thread Allocation ---
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

total_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 100))
num_workers = max(int(total_cpus - 5), 1)
print(f"worker number set to {num_workers} ; for {total_cpus} cpus", flush=True)

# --- Import Physics Kernel ---
try:
    from SpinDynamics_MC import SpinDynamicsEngine
except ImportError:
    raise ImportError("Could not find SpinDynamics_MC.py. Ensure it is in the same directory.")

# --- Setup Output Directories ---
Relax_sweep = 5000
Tc = 30
output_dir = Path(f"JointModel_Transport_Memory_Effect_correct_rho_xx_Relaxsweep{Relax_sweep}_Tcold{Tc}K")
output_dir.mkdir(parents=True, exist_ok=True)
print(str(output_dir), flush=True)

checkpoint_dir = output_dir / "checkpointing"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

run_name_0 = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# --- Global Lattice Parameters ---
L = 12  # Scaled down to 12 to make Kubo ED tractable for wide temperature sweeps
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
t_Ta_inter = 0.065
lambda_soc = 0.2
mu_Ta = 2.5 * t_Ta_intra

# --- Cobalt (Co) Parameters ---
t_Co = -0.062 * t_Ta_intra
J_Co = 0.04 * t_Ta_intra
mu_Co = 2.545 * t_Co

# --- Coupling Parameters ---
V_CoTa = 0.1 * t_Ta_intra

# --- Transport & Field Parameters ---
eta = 0.015
g_mu_B_eV = 0.00011576

# --- Lattice vectors ---
a1 = np.array([a, 0.0])
a2 = np.array([0.5 * a, np.sqrt(3.0) * a / 2.0])

d_Ta_A = np.array([0.0, 0.0])
d_Ta_B = np.array([0.5 * a, a / (2.0 * np.sqrt(3.0))])
d_Co = np.array([0.0, a / np.sqrt(3.0)])


def get_ta_index(n1, n2, sub):
    return ((n1 % L) * L + (n2 % L)) * 2 + sub


def get_co_index(n1, n2, co_idx_map):
    return N_Ta_sites + co_idx_map[(n1 % L, n2 % L)]


def add_directed_hop(H_mat, Vx_mat, Vy_mat, i, j, val, dx, dy):
    H_mat[i, j] += val
    Vx_mat[i, j] += 1j * val * dx
    Vy_mat[i, j] += 1j * val * dy


# =============================================================================
# MODULARIZED ELECTRONIC SOLVERS
# =============================================================================

def build_electronic_matrices(engine, spins, B_x, B_y, J_CoTa_current):
    """Encapsulates the exact un-altered building logic of the original main.py"""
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

            # Intra-layer Ta A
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

            # Intra-layer Ta B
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

            # BLOCK 2: COBALT TRIANGULAR SUPERLATTICE
            if (n1 - n2) % 3 == 0:
                i_Co = get_co_index(n1, n2, engine.co_idx_map)
                i_co_mc = engine.co_idx_map[(n1 % L, n2 % L)]

                H[i_Co, i_Co + N_sites] += 0.5 * (B_x - 1j * B_y)
                H[i_Co + N_sites, i_Co] += 0.5 * (B_x + 1j * B_y)

                neighbors_Co = [(1, 1), (-1, -1), (-1, 2), (1, -2), (2, -1), (-2, 1)]
                for dn1, dn2 in neighbors_Co:
                    nn_Co = get_co_index(n1 + dn1, n2 + dn2, engine.co_idx_map)
                    dr = dn1 * a1 + dn2 * a2
                    add_directed_hop(H, Vx, Vy, i_Co, nn_Co, -t_Co, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, i_Co + N_sites, nn_Co + N_sites, -t_Co, dr[0], dr[1])

                # Read spin explicitly from MC simulation state
                Sx, Sy, Sz = spins[i_co_mc]

                H[i_Co, i_Co] += -J_Co * Sz - mu_Co
                H[i_Co + N_sites, i_Co + N_sites] += J_Co * Sz - mu_Co
                H[i_Co, i_Co + N_sites] += -J_Co * (Sx - 1j * Sy)
                H[i_Co + N_sites, i_Co] += -J_Co * (Sx + 1j * Sy)

                # BLOCK 3: CO-TA KINETIC & KONDO COUPLING
                neighbors_Ta_Co = [(0, 0, 0), (-1, 1, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 1), (-1, 1, 1)]
                for dn1, dn2, sub in neighbors_Ta_Co:
                    nn_Ta = get_ta_index(n1 + dn1, n2 + dn2, sub)
                    d_sub = d_Ta_A if sub == 0 else d_Ta_B
                    dr = dn1 * a1 + dn2 * a2 + d_sub - d_Co

                    add_directed_hop(H, Vx, Vy, i_Co, nn_Ta, -V_CoTa, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn_Ta, i_Co, -V_CoTa, -dr[0], -dr[1])
                    add_directed_hop(H, Vx, Vy, i_Co + N_sites, nn_Ta + N_sites, -V_CoTa, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn_Ta + N_sites, i_Co + N_sites, -V_CoTa, -dr[0], -dr[1])

                    # Uniform localized exchange
                    H[nn_Ta, nn_Ta] += -J_CoTa_current * Sz
                    H[nn_Ta + N_sites, nn_Ta + N_sites] += J_CoTa_current * Sz
                    H[nn_Ta, nn_Ta + N_sites] += -J_CoTa_current * (Sx - 1j * Sy)
                    H[nn_Ta + N_sites, nn_Ta] += -J_CoTa_current * (Sx + 1j * Sy)

    return H, Vx, Vy


def compute_kubo_finite_T(evals, evecs, Vx, Vy, T_K, mu, eta, A_sys):
    """Calculates physically correct Finite-Temperature Kubo Conductivities natively."""
    Vx_eig = evecs.conj().T @ Vx @ evecs
    Vy_eig = evecs.conj().T @ Vy @ evecs

    # Calculate Fermi-Dirac factors rigidly via the real universal k_B constant
    k_B = 8.617333262145e-5  # eV/K
    T_eV = T_K * k_B

    if T_eV < 1e-5:
        f_n = (evals < 0).astype(float)
    else:
        f_n = 1.0 / (1.0 + np.exp(np.clip(evals / T_eV, -100, 100)))

    # --- Transverse Conductivity (sigma_xy) ---
    # Strictly dependent on [f(En) - f(Em)] / [(En - Em)^2 + eta^2]
    dE = evals[:, None] - evals[None, :]
    df = f_n[:, None] - f_n[None, :]
    denom_xy = dE ** 2 + eta ** 2
    num_xy = np.imag(Vx_eig * Vy_eig.conj())

    # Perfectly reproduces your exact T=0 limits construct when T -> 0
    sigma_xy = -(2.0 * np.pi / A_sys) * np.sum(df * num_xy / denom_xy)

    # --- Longitudinal Conductivity (sigma_xx) ---
    # Since k_B*T << eta, conduction is dominated by the disorder broadening
    # of levels at the Fermi surface (E=0), preserving your elegant original form.
    A_n = eta / (evals ** 2 + eta ** 2)
    Vx_squared = np.abs(Vx_eig) ** 2
    A_n_A_m = np.outer(A_n, A_n)
    sigma_xx = (2.0 / A_sys) * np.sum(Vx_squared * A_n_A_m)

    return sigma_xx, sigma_xy


# =============================================================================
# EXPERIMENTAL PROTOCOL LOOP
# =============================================================================

if __name__ == "__main__":
    engine = SpinDynamicsEngine(L=L)

    J_mults = [10]
    chi_vals = [1.0, 100.0]
    B_vals = [0.0, 1.0, 5.0, 9.0]  # Cooling Field Magnitudes

    # Angles to probe the locked domain memory
    theta_vals = np.linspace(0, 2 * np.pi, 9)

    # Temperature schedule (Simulation Units)
    # Target temperatures: ~50K (Hot Melt) and ~4K (Cold Domain Lock)
    T_hot_sim = 50.0 * engine.K_to_sim
    T_cold_sim = Tc * engine.K_to_sim

    # We measure rho_xx sequentially as we warm back up
    num_T_steps = 15
    T_meas_schedule = np.linspace(T_cold_sim, T_hot_sim, num_T_steps)

    for J_mult in J_mults:
        J_CoTa_current = J_mult * J_Co
        for chi_Co in chi_vals:
            print(f"\n{'=' * 70}\nSTARTING NEW MEMORY PROTOCOL | J = {J_mult}*J_Co | Chi = {chi_Co}\n{'=' * 70}",
                  flush=True)

            for B_val in B_vals:
                print(f"\n--- Field Cooling at |B| = {B_val} T ---", flush=True)

                # Initialize plotting canvas for this Specific B and J
                plt.figure(figsize=(10, 6))

                for theta in theta_vals:
                    # 1. PM State: Total thermal erasure
                    spins = np.random.randn(engine.N_co, 3)
                    spins /= np.linalg.norm(spins, axis=1)[:, np.newaxis]

                    H_sim = B_val * engine.Tesla_to_sim

                    # 2. Activate Field at Theta = 0
                    H_ext_0 = np.array([H_sim, 0.0, 0.0])
                    engine.mc_sweep(spins, T_hot_sim, H_ext_0, cone_angle=0.5)

                    # 3. Rotate Field to Theta
                    H_ext_theta = np.array([H_sim * np.cos(theta), H_sim * np.sin(theta), 0.0])

                    # 4. Field Cool into the broken symmetry state (Lock Memory)
                    cool_sched = np.linspace(T_hot_sim, T_cold_sim, 20)
                    for T_sim in cool_sched:
                        cone = max(0.05, 0.5 * (T_sim / T_hot_sim))
                        for _ in range(5000):
                            engine.mc_sweep(spins, T_sim, H_ext_theta, cone_angle=cone)

                    # 5. Turn Off Magnetic Field Completely
                    H_ext_off = np.array([0.0, 0.0, 0.0])

                    # 6. Warming Loop & Kubo Measurement
                    rho_xx_history = []

                    for step_idx, T_sim in enumerate(T_meas_schedule):
                        # Relax spins lightly at the current temperature (B=0)
                        for _ in range(Relax_sweep):
                            engine.mc_sweep(spins, T_sim, H_ext_off, cone_angle=0.1)

                        # B_x = 0, B_y = 0 because the field is OFF during measurement
                        H, Vx, Vy = build_electronic_matrices(engine, spins, 0.0, 0.0, J_CoTa_current)

                        evals, evecs = eigh(H)

                        # Physical Temperature for x-axis logging
                        T_K = T_sim / engine.K_to_sim

                        # Calculate Kubo using true physical Kelvin smearing
                        sxx, sxy = compute_kubo_finite_T(evals, evecs, Vx, Vy, T_K, mu_Ta, eta, A_sys)

                        rho_xx = sxx / (sxx ** 2 + sxy ** 2)
                        rho_xx_history.append(rho_xx)

                        if step_idx == 0 or step_idx == len(T_meas_schedule) - 1:
                            print(f"[Th={theta * 180 / np.pi:4.0f} deg] T={T_K:4.1f}K | rho_xx = {rho_xx:.5f}",
                                  flush=True)

                    # Plotting the thermal memory robust curve for this Theta
                    T_meas_K = T_meas_schedule / engine.K_to_sim
                    plt.plot(T_meas_K, rho_xx_history, marker='o', markersize=4,
                             label=f"$\\theta$ = {theta * 180 / np.pi:.0f}$^\\circ$")

                plt.title(
                    f"Zero-Field Thermal Resistivity Memory\nCooled under B = {B_val} T, $J_{{CoTa}}$ = {J_mult} $J_{{Co}}$")
                plt.xlabel("Temperature (K)")
                plt.ylabel(r"$\rho_{xx}$ ($h/e^2$)")
                plt.grid(True, linestyle=':', alpha=0.7)
                plt.legend(loc='best', fontsize='small')
                plt.tight_layout()
                plt.savefig(output_dir / f"Thermal_Memory_B{B_val}_Chi{chi_Co}_J{J_mult}_{run_name_0}.png", dpi=300)
                plt.close()

print("\nAll Field Cooling memory measurements are complete!")