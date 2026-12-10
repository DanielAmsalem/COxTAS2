import os
from pathlib import Path

# --- Setup SLURM Worker and Thread Allocation ---
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

total_cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 100))
num_workers = max(int(total_cpus - 5), 1)
print(f"worker number set to {num_workers} ; for {total_cpus} cpus", flush=True)

# --- Setup Output Directories ---
sweeps = 5000
output_dir = Path(f"Spin_phase_diagram_MC_{sweeps}sweeps___newLogic_mstag0_4")
output_dir.mkdir(parents=True, exist_ok=True)
print(f"Output directory: {output_dir.resolve()}", flush=True)

# --- Standard Imports ---
import numpy as np
import matplotlib.pyplot as plt
import time
import concurrent.futures


class SpinDynamicsEngine:
    def __init__(self, L=30):
        self.L = L
        self.N_cells = L * L
        self.N_co = self.N_cells // 3

        # Hamiltonian Parameters (Strictly Philip's Model)
        self.J1 = 1.0  # NN Antiferromagnetic
        self.J2 = 0.5  # NNN Frustration
        self.D_mag = 0.05  # DM Interaction
        self.B_bq = 0.25  # Biquadratic (3Q Stabilizer)
        self.K_ani = 0.01  # Easy-plane anisotropy (Penalizes Sz with +)

        # --- Physics to Simulation Dictionary ---
        # Anchor: 3Q melts at ~26K physically, and ~0.8 in simulation units
        self.K_to_sim = 0.8 / 26.0
        # Anchor: 3Q melts into polarized at ~2T physically, and ~1.5 in simulation units
        self.Tesla_to_sim = 1.5 / 2.0

        self.build_lattice()

    def build_lattice(self):
        """Maps the Cobalt atoms from the Ta grid and pre-computes neighbor lists."""
        print(f"Building Cobalt Superlattice mapping for L={self.L}...")
        self.co_idx_map = {}
        self.idx_to_coord = {}

        counter = 0
        for n1 in range(self.L):
            for n2 in range(self.L):
                if (n1 - n2) % 3 == 0:
                    self.co_idx_map[(n1, n2)] = counter
                    self.idx_to_coord[counter] = (n1, n2)
                    counter += 1

        # Neighbor distance vectors in the (n1, n2) primitive basis
        self.nn_vecs = [(1, 1), (-1, 2), (2, -1), (-1, -1), (1, -2), (-2, 1)]
        # DMI sign explicitly bound to the direction of the bond
        self.dmi_signs = [1, 1, 1, -1, -1, -1]
        self.nnn_vecs = [(3, 0), (0, 3), (-3, 3), (-3, 0), (0, -3), (3, -3)]

        self.NN_list = np.zeros((self.N_co, 6), dtype=int)
        self.DMI_list = np.zeros((self.N_co, 6), dtype=float)
        self.NNN_list = np.zeros((self.N_co, 6), dtype=int)
        self.Triangles = []

        # 1. Separate the lattice into two sub-lists: Up_Triangles and Down_Triangles.
        self.Up_Triangles = []
        self.Down_Triangles = []

        # FIXED B: Properly initialize the three sublattice phase arrays
        self.Sublattice_Phase1 = np.zeros(self.N_co)
        self.Sublattice_Phase2 = np.zeros(self.N_co)
        self.Sublattice_Phase3 = np.zeros(self.N_co)

        for i in range(self.N_co):
            n1, n2 = self.idx_to_coord[i]

            x = (2 * n1 + n2) // 3
            y = (-n1 + n2) // 3

            self.Sublattice_Phase1[i] = (-1) ** x
            self.Sublattice_Phase2[i] = (-1) ** y
            self.Sublattice_Phase3[i] = (-1) ** (x + y)

            for v_idx, (dn1, dn2) in enumerate(self.nn_vecs):
                nb_coord = ((n1 + dn1) % self.L, (n2 + dn2) % self.L)
                self.NN_list[i, v_idx] = self.co_idx_map[nb_coord]
                self.DMI_list[i, v_idx] = self.dmi_signs[v_idx] * self.D_mag

            # NNN mapping
            for v_idx, (dn1, dn2) in enumerate(self.nnn_vecs):
                nb_coord = ((n1 + dn1) % self.L, (n2 + dn2) % self.L)
                self.NNN_list[i, v_idx] = self.co_idx_map[nb_coord]

            t1 = self.co_idx_map[((n1 + 1) % self.L, (n2 + 1) % self.L)]
            t2 = self.co_idx_map[((n1 - 1) % self.L, (n2 + 2) % self.L)]
            self.Triangles.append((i, t1, t2))

            # Up Triangle mapping
            up_t1 = self.co_idx_map[((n1 + 1) % self.L, (n2 + 1) % self.L)]
            up_t2 = self.co_idx_map[((n1 - 1) % self.L, (n2 + 2) % self.L)]
            self.Up_Triangles.append((i, up_t1, up_t2))

            # Down Triangle mapping
            down_t1 = self.co_idx_map[((n1 - 1) % self.L, (n2 - 1) % self.L)]
            down_t2 = self.co_idx_map[((n1 + 1) % self.L, (n2 - 2) % self.L)]
            self.Down_Triangles.append((i, down_t1, down_t2))

    def get_local_energy(self, i, spin_candidate, spins, H_ext):
        """Calculates the energy of a single spin interacting with its environment."""
        E = 0.0

        # NN Exchange, DMI, and Biquadratic
        for v_idx in range(6):
            nn_idx = self.NN_list[i, v_idx]
            S_j = spins[nn_idx]
            dot_val = np.dot(spin_candidate, S_j)

            E += self.J1 * dot_val
            E += self.B_bq * (dot_val ** 2)

            cross_z = spin_candidate[0] * S_j[1] - spin_candidate[1] * S_j[0]
            E += self.DMI_list[i, v_idx] * cross_z

        # NNN Exchange
        for v_idx in range(6):
            nnn_idx = self.NNN_list[i, v_idx]
            E += self.J2 * np.dot(spin_candidate, spins[nnn_idx])

        E += self.K_ani * (spin_candidate[2] ** 2)
        E -= np.dot(H_ext, spin_candidate)

        return E

    def mc_sweep(self, spins, T, H_ext, cone_angle=0.2):
        """Performs one full Monte Carlo sweep."""
        accepted = 0
        for _ in range(self.N_co):
            i = np.random.randint(0, self.N_co)
            S_old = spins[i]

            step = np.random.normal(0, cone_angle, 3)
            S_new = S_old + step
            S_new = S_new / np.linalg.norm(S_new)

            E_old = self.get_local_energy(i, S_old, spins, H_ext)
            E_new = self.get_local_energy(i, S_new, spins, H_ext)
            dE = E_new - E_old

            if dE < 0 or np.random.rand() < np.exp(-dE / T):
                spins[i] = S_new
                accepted += 1

        return accepted / self.N_co

    def simulated_annealing(self, H_ext, T_init=1.5, T_final=0.01, steps=20, sweeps_per_step=1000):
        """Cools the lattice from a paramagnetic melt down to T_final."""
        spins = np.random.randn(self.N_co, 3)
        spins /= np.linalg.norm(spins, axis=1)[:, np.newaxis]

        T_schedule = np.linspace(T_init, T_final, steps)

        for T in T_schedule:
            cone = max(0.05, 0.5 * (T / T_init))
            for _ in range(sweeps_per_step):
                self.mc_sweep(spins, T, H_ext, cone_angle=cone)

        return spins

    def calculate_observables(self, spins):
        """Calculates Scalar Chirality, Vector Chirality, M_net, M_stag, and NN Correlation."""
        M_net = np.linalg.norm(np.mean(spins, axis=0))

        # This properly captures stripes even if they form perfectly in the XY-plane
        M_stag_vec1 = np.mean(spins * self.Sublattice_Phase1[:, np.newaxis], axis=0)
        M_stag_vec2 = np.mean(spins * self.Sublattice_Phase2[:, np.newaxis], axis=0)
        M_stag_vec3 = np.mean(spins * self.Sublattice_Phase3[:, np.newaxis], axis=0)
        M_stag = max(np.linalg.norm(M_stag_vec1), np.linalg.norm(M_stag_vec2), np.linalg.norm(M_stag_vec3))

        chi_sc_total = 0.0
        chi_vec_total = 0.0

        for (i, j, k) in self.Triangles:
            chi_sc_total += np.dot(spins[i], np.cross(spins[j], spins[k]))

        for (i, j, k) in self.Up_Triangles:
            v1 = spins[i][0] * spins[j][1] - spins[i][1] * spins[j][0]
            v2 = spins[j][0] * spins[k][1] - spins[j][1] * spins[k][0]
            v3 = spins[k][0] * spins[i][1] - spins[k][1] * spins[i][0]
            chi_vec_total += v1 + v2 + v3

        # FIXED A: Correct divisors appended to match the sub-lists they were calculated on
        chi_sc = abs(chi_sc_total) / len(self.Triangles)
        chi_vec = abs(chi_vec_total) / (3.0 * len(self.Up_Triangles))

        # Nearest-Neighbor Correlation
        corr_nn = 0.0
        for i in range(self.N_co):
            for v_idx in range(6):
                nn_idx = self.NN_list[i, v_idx]
                corr_nn += np.dot(spins[i], spins[nn_idx])
        corr_nn /= (self.N_co * 6)

        return chi_sc, chi_vec, M_net, M_stag, corr_nn

    def run_single_pixel(self, h_idx, t_idx, H_mag_T, T_val_K, sweeps_per_step):
        """Isolated worker function for the multiprocessing pool."""
        np.random.seed()

        T_sim = max(T_val_K * self.K_to_sim, 0.001)
        H_sim = H_mag_T * self.Tesla_to_sim

        # External field strictly applied along Z-axis
        H_ext = np.array([0.0, 0.0, H_sim])

        relaxed_spins = self.simulated_annealing(H_ext, T_init=1.5, T_final=T_sim, steps=20,
                                                 sweeps_per_step=sweeps_per_step)

        chi_sc, chi_vec, m_net, m_stag, corr_nn = self.calculate_observables(relaxed_spins)

        return h_idx, t_idx, H_mag_T, T_val_K, chi_sc, chi_vec, m_net, m_stag, corr_nn

    def get_phase_diagram(self, workers=1, sweeps=5000):
        T_vals = np.linspace(0.1, 40.0, 15)
        H_vals = np.linspace(0.0, 15.0, 30)

        Chi_Map = np.zeros((len(H_vals), len(T_vals)))
        ChiVec_Map = np.zeros((len(H_vals), len(T_vals)))
        Phase_Map = np.zeros((len(H_vals), len(T_vals)))
        Mnet_Map = np.zeros((len(H_vals), len(T_vals)))
        Mstag_Map = np.zeros((len(H_vals), len(T_vals)))
        Corr_Map = np.zeros((len(H_vals), len(T_vals)))

        with open(output_dir / "simulation_parameters.txt", "w") as f:
            f.write("=== Monte Carlo Simulation Parameters ===\n")
            f.write(f"Grid Size: {self.L}x{self.L} (Cobalt sites: {self.N_co})\n")
            f.write(f"Sweeps per annealing step: {sweeps}\n")
            f.write(f"T points: {len(T_vals)} | Range: {T_vals[0]:.1f}K to {T_vals[-1]:.1f}K\n")
            f.write(f"H points: {len(H_vals)} | Range: {H_vals[0]:.1f}T to {H_vals[-1]:.1f}T\n")
            f.write("\n=== Hamiltonian Parameters ===\n")
            f.write(f"J1 (NN): {self.J1}\n")
            f.write(f"J2 (NNN): {self.J2}\n")
            f.write(f"D_mag (DMI): {self.D_mag}\n")
            f.write(f"B_bq (Biquadratic): {self.B_bq}\n")
            f.write(f"K_ani (Easy-plane): {self.K_ani}\n")
            f.write("\n=== Physics to Sim Conversions ===\n")
            f.write(f"K_to_sim: {self.K_to_sim}\n")
            f.write(f"Tesla_to_sim: {self.Tesla_to_sim}\n")

        tasks = []
        for h_idx, H_mag_T in enumerate(H_vals):
            for t_idx, T_val_K in enumerate(T_vals):
                tasks.append((h_idx, t_idx, H_mag_T, T_val_K, sweeps))

        total_tasks = len(tasks)
        completed_tasks = 0

        print(f"\nStarting Phase Diagram Generation using {workers} parallel workers...")
        start_time = time.time()

        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(self.run_single_pixel, *task) for task in tasks]

            for future in concurrent.futures.as_completed(futures):
                completed_tasks += 1
                try:
                    h_idx, t_idx, H_mag_T, T_val_K, chi_sc, chi_vec, m_net, m_stag, corr_nn = future.result()

                    # 1. Update Continuous Maps
                    Chi_Map[h_idx, t_idx] = chi_sc
                    ChiVec_Map[h_idx, t_idx] = chi_vec
                    Mnet_Map[h_idx, t_idx] = m_net
                    Mstag_Map[h_idx, t_idx] = m_stag
                    Corr_Map[h_idx, t_idx] = corr_nn

                    # --- 6 PHASES FUNNEL ---
                    if chi_sc > 0.1:
                        Phase_Map[h_idx, t_idx] = 2
                        phase_str = "Tetra (3Q)"

                    elif m_net > 0.8:
                        Phase_Map[h_idx, t_idx] = 5
                        phase_str = "Polarized"

                    elif chi_vec > 0.1:
                        Phase_Map[h_idx, t_idx] = 1
                        phase_str = "120"

                    elif m_stag > 0.4:
                        Phase_Map[h_idx, t_idx] = 3
                        phase_str = "Nematic (Stripe)"

                    elif abs(corr_nn) < 0.1:
                        Phase_Map[h_idx, t_idx] = 0
                        phase_str = "PM"

                    else:
                        Phase_Map[h_idx, t_idx] = 4
                        phase_str = "non-nematic achiral"

                    print(
                        f"[Worker Progress: {completed_tasks}/{total_tasks}] H={H_mag_T:.1f}T, T={T_val_K:.1f}K | Corr={corr_nn:.2f}, Chi_vec={chi_vec:.3f}, M_stag={m_stag:.3f} | [{phase_str}]",
                        flush=True)

                except Exception as exc:
                    print(f"[Worker Progress: {completed_tasks}/{total_tasks}] Exception: {exc}", flush=True)

        print(f"Diagrams completed in {time.time() - start_time:.1f} seconds.")

        # --- PLOT 1: Continuous Scalar Spin Chirality Map ---
        plt.figure(figsize=(9, 7))
        X, Y = np.meshgrid(T_vals, H_vals)
        im = plt.pcolormesh(X, Y, Chi_Map, shading='auto', cmap='hot_r')
        plt.colorbar(im, label='|Scalar Spin Chirality| ($\chi_{sc}$)')
        plt.title("Magnetic Phase Diagram of $Co_{1/3}TaS_2$\n(Continuous Scalar Chirality)")
        plt.xlabel("Temperature (Kelvin)")
        plt.ylabel("Out-of-Plane Magnetic Field $H_z$ (Tesla)")
        plt.contour(X, Y, Chi_Map, levels=[0.15], colors='blue', linewidths=2, linestyles='--')
        plt.tight_layout()
        plt.savefig(output_dir / "MC_Phase_Diagram_Chirality_Scalar.png", dpi=300)
        plt.close()

        # --- PLOT 2: Continuous Vector Spin Chirality Map ---
        plt.figure(figsize=(9, 7))
        im_vec = plt.pcolormesh(X, Y, ChiVec_Map, shading='auto', cmap='hot_r')
        plt.colorbar(im_vec, label='|Vector Spin Chirality| (XY-Circulation)')
        plt.title("Magnetic Phase Diagram of $Co_{1/3}TaS_2$\n(Continuous Vector Chirality)")
        plt.xlabel("Temperature (Kelvin)")
        plt.ylabel("Out-of-Plane Magnetic Field $H_z$ (Tesla)")
        plt.contour(X, Y, ChiVec_Map, levels=[0.1], colors='cyan', linewidths=2, linestyles='--')
        plt.tight_layout()
        plt.savefig(output_dir / "MC_Phase_Diagram_Chirality_Vector.png", dpi=300)
        plt.close()

        # --- PLOT 3: Discrete Phase Classification Map ---
        plt.figure(figsize=(10, 7))
        cmap_discrete = plt.get_cmap('tab10', 6)
        im_phase = plt.pcolormesh(X, Y, Phase_Map, shading='auto', cmap=cmap_discrete, vmin=-0.5, vmax=5.5)
        cbar = plt.colorbar(im_phase, ticks=[0, 1, 2, 3, 4, 5])
        cbar.ax.set_yticklabels(['PM', '120', 'Tetra (3Q)', 'Nematic', 'non-nematic achiral', 'Polarized'])
        plt.title("Magnetic Phase Diagram of $Co_{1/3}TaS_2$\n")
        plt.xlabel("Temperature (Kelvin)")
        plt.ylabel("Out-of-Plane Magnetic Field $H_z$ (Tesla)")
        plt.tight_layout()
        plt.savefig(output_dir / "MC_Phase_Diagram_Discrete.png", dpi=300)
        plt.close()

        # --- PLOT 4: Continuous Net Magnetization Map ---
        plt.figure(figsize=(9, 7))
        im_mnet = plt.pcolormesh(X, Y, Mnet_Map, shading='auto', cmap='viridis')
        plt.colorbar(im_mnet, label='Net Magnetization ($M_{net}$)')
        plt.title("Magnetic Phase Diagram of $Co_{1/3}TaS_2$\n(Net Magnetization Map)")
        plt.xlabel("Temperature (Kelvin)")
        plt.ylabel("Out-of-Plane Magnetic Field $H_z$ (Tesla)")
        plt.contour(X, Y, Mnet_Map, levels=[0.1, 0.4, 0.8], colors='white', linewidths=1, linestyles='--')
        plt.tight_layout()
        plt.savefig(output_dir / "MC_Phase_Diagram_Mnet.png", dpi=300)
        plt.close()

        # --- PLOT 5: Continuous Staggered Magnetization Map ---
        plt.figure(figsize=(9, 7))
        im_mstag = plt.pcolormesh(X, Y, Mstag_Map, shading='auto', cmap='plasma')
        plt.colorbar(im_mstag, label='Staggered Magnetization ($M_{stag}$)')
        plt.title("Magnetic Phase Diagram of $Co_{1/3}TaS_2$\n(Staggered Stripe Magnetization)")
        plt.xlabel("Temperature (Kelvin)")
        plt.ylabel("Out-of-Plane Magnetic Field $H_z$ (Tesla)")
        plt.contour(X, Y, Mstag_Map, levels=[0.1], colors='red', linewidths=2, linestyles='--')
        plt.tight_layout()
        plt.savefig(output_dir / "MC_Phase_Diagram_Mstag.png", dpi=300)
        plt.close()

        # --- PLOT 6: Continuous Nearest-Neighbor Correlation Map ---
        plt.figure(figsize=(9, 7))
        im_corr = plt.pcolormesh(X, Y, Corr_Map, shading='auto', cmap='coolwarm')
        plt.colorbar(im_corr, label='Nearest-Neighbor Correlation ($Corr_{nn}$)')
        plt.title("Magnetic Phase Diagram of $Co_{1/3}TaS_2$\n(Nearest-Neighbor Correlation)")
        plt.xlabel("Temperature (Kelvin)")
        plt.ylabel("Out-of-Plane Magnetic Field $H_z$ (Tesla)")
        plt.contour(X, Y, Corr_Map, levels=[-0.1, 0.2], colors='black', linewidths=1, linestyles='--')
        plt.tight_layout()
        plt.savefig(output_dir / "MC_Phase_Diagram_NN_Corr.png", dpi=300)
        plt.close()

        print(f"Saved all 5 maps to {output_dir.resolve()}")


if __name__ == "__main__":
    engine = SpinDynamicsEngine(L=30)
    engine.get_phase_diagram(workers=num_workers, sweeps=sweeps)
