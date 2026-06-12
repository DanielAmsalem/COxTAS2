import os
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
sweeps = 5000
output_dir = Path(f"Spin_phase_daigram_MC_1000{sweeps}")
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

        # Hamiltonian Parameters (Philip's Model)
        self.J1 = 1.0  # NN Antiferromagnetic
        self.J2 = 0.5  # NNN Frustration
        self.D_mag = 0.05  # DM Interaction (out-of-plane)
        self.B_bq = 0.25  # Biquadratic (3Q Stabilizer)
        self.K_ani = 0.01  # Easy-axis anisotropy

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
        self.Sublattice_Phase = np.zeros(self.N_co)  # For staggered stripe tracking

        for i in range(self.N_co):
            n1, n2 = self.idx_to_coord[i]

            # Simple stripe sublattice phase (-1 or 1) based on row parity
            self.Sublattice_Phase[i] = (-1) ** ((2 * n1 + n2) // 3)

            # NN and DMI mapping
            for v_idx, (dn1, dn2) in enumerate(self.nn_vecs):
                nb_coord = ((n1 + dn1) % self.L, (n2 + dn2) % self.L)
                self.NN_list[i, v_idx] = self.co_idx_map[nb_coord]
                self.DMI_list[i, v_idx] = self.dmi_signs[v_idx] * self.D_mag

            # NNN mapping
            for v_idx, (dn1, dn2) in enumerate(self.nnn_vecs):
                nb_coord = ((n1 + dn1) % self.L, (n2 + dn2) % self.L)
                self.NNN_list[i, v_idx] = self.co_idx_map[nb_coord]

            # Triangle mapping
            t1 = self.co_idx_map[((n1 + 1) % self.L, (n2 + 1) % self.L)]
            t2 = self.co_idx_map[((n1 - 1) % self.L, (n2 + 2) % self.L)]
            self.Triangles.append((i, t1, t2))

    def get_local_energy(self, i, spin_candidate, spins, H_ext):
        """Calculates the energy of a single spin interacting with its environment."""
        E = 0.0

        # 1, 3, 4: NN Exchange, DMI, and Biquadratic
        for v_idx in range(6):
            nn_idx = self.NN_list[i, v_idx]
            S_j = spins[nn_idx]
            dot_val = np.dot(spin_candidate, S_j)

            E += self.J1 * dot_val
            E += self.B_bq * (dot_val ** 2)

            cross_z = spin_candidate[0] * S_j[1] - spin_candidate[1] * S_j[0]
            E += self.DMI_list[i, v_idx] * cross_z

        # 2: NNN Exchange
        for v_idx in range(6):
            nnn_idx = self.NNN_list[i, v_idx]
            E += self.J2 * np.dot(spin_candidate, spins[nnn_idx])

        # 5: Easy-Axis Anisotropy
        E -= self.K_ani * (spin_candidate[2] ** 2)

        # 6: External Zeeman Field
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
        """Calculates scalar spin chirality, net magnetization, and staggered magnetization."""
        M_net = np.linalg.norm(np.mean(spins, axis=0))

        # Staggered (Stripe) Magnetization
        M_stag_vec = np.mean(spins * self.Sublattice_Phase[:, np.newaxis], axis=0)
        M_stag = np.linalg.norm(M_stag_vec)

        chi_sc = 0.0
        for (i, j, k) in self.Triangles:
            chi_sc += np.dot(spins[i], np.cross(spins[j], spins[k]))
        chi_sc /= len(self.Triangles)

        return abs(chi_sc), M_net, M_stag

    def is_PM(self, chi_sc, M_net, M_stag):
        """Determines if the sample is fully Paramagnetic (melted)."""
        # If thermal noise destroys chirality, ferromagnetism, AND stripe order, it is PM.
        thresh = 0.05
        return (chi_sc < thresh) and (M_net < thresh) and (M_stag < thresh)

    def run_single_pixel(self, h_idx, t_idx, H_mag_T, T_val_K, sweeps_per_step):
        """Isolated worker function for the multiprocessing pool."""
        # CRITICAL: Reseed the RNG so Linux fork doesn't copy the random state!
        np.random.seed()

        # Convert Physics Units to Simulation Units
        T_sim = max(T_val_K * self.K_to_sim, 0.001)  # Prevent absolute 0 division
        H_sim = H_mag_T * self.Tesla_to_sim
        H_ext = np.array([H_sim, 0.0, 0.0])

        # T_init is high enough (1.5 sim units ~ 48 K) to melt the system initially
        relaxed_spins = self.simulated_annealing(H_ext, T_init=1.5, T_final=T_sim, steps=20,
                                                 sweeps_per_step=sweeps_per_step)

        chi_sc, m_net, m_stag = self.calculate_observables(relaxed_spins)
        pm_flag = self.is_PM(chi_sc, m_net, m_stag)

        return h_idx, t_idx, H_mag_T, T_val_K, chi_sc, m_net, pm_flag

    def get_phase_diagram(self, workers=1, sweeps=5000):
        """Generates the T vs H_ext Phase Diagram mapped by Scalar Spin Chirality using Multiprocessing."""
        # Scanning exactly the physical ranges requested
        T_vals = np.linspace(0.1, 40.0, 15)  # 0 to 40 Kelvin
        H_vals = np.linspace(0.0, 8.0, 15)  # 0 to 8 Tesla

        Chi_Map = np.zeros((len(H_vals), len(T_vals)))

        tasks = []
        for h_idx, H_mag_T in enumerate(H_vals):
            for t_idx, T_val_K in enumerate(T_vals):
                tasks.append((h_idx, t_idx, H_mag_T, T_val_K, sweeps))

        print(f"\nStarting Phase Diagram Generation using {workers} parallel workers...")
        start_time = time.time()

        # Distributed Embarrassingly Parallel Workload
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(self.run_single_pixel, *task) for task in tasks]

            for future in concurrent.futures.as_completed(futures):
                try:
                    h_idx, t_idx, H_mag_T, T_val_K, chi_sc, m_net, pm_flag = future.result()
                    Chi_Map[h_idx, t_idx] = chi_sc

                    phase_str = "PM" if pm_flag else ("3Q" if chi_sc > 0.1 else "Polarized/Other")
                    print(f"H={H_mag_T:.1f}T, T={T_val_K:.1f}K | Chi={chi_sc:.3f}, M={m_net:.3f} | [{phase_str}]",
                          flush=True)
                except Exception as exc:
                    print(f"A worker generated an exception: {exc}", flush=True)

        print(f"Diagram completed in {time.time() - start_time:.1f} seconds.")

        # Plotting the diagram
        plt.figure(figsize=(9, 7))

        X, Y = np.meshgrid(T_vals, H_vals)
        # Replaced custom color map with standard 'hot_r' (white -> yellow -> red -> black)
        im = plt.pcolormesh(X, Y, Chi_Map, shading='auto', cmap='hot_r')
        plt.colorbar(im, label='|Scalar Spin Chirality| ($\chi_{sc}$)')
        plt.title("Magnetic Phase Diagram of $Co_{1/3}TaS_2$\n(Physical Units Mapping)")
        plt.xlabel("Temperature (Kelvin)")
        plt.ylabel("In-Plane Magnetic Field (Tesla)")

        # Approximate 3Q phase boundary contour
        plt.contour(X, Y, Chi_Map, levels=[0.2], colors='blue', linewidths=2, linestyles='--')

        plt.tight_layout()
        save_path = output_dir / "MC_Phase_Diagram.png"
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Saved to {save_path.resolve()}")


if __name__ == "__main__":
    engine = SpinDynamicsEngine(L=30)
    # Executing the full parallel grid mapping
    engine.get_phase_diagram(workers=num_workers, sweeps=sweeps)
