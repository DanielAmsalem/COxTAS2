# -*- coding: utf-8 -*-
import os
import sys
import datetime
import concurrent.futures
import json

"""
JOB 8 (AMR): CONSTRUCTION INSTEAD OF ABLATION -- T=0 zfAMR at h = 40 T, chi = 100, NO ZEEMAN, NO RASHBA
The model is built up term by term (all other parameters as in Job 1 / Job 6):
  C1_Co            Co layer only: t_Co, J_Co, mu_Co; no Ta (both Ta layers removed), J_CoTa = V_CoTa = 0
  C2_TaA           + Ta layer A with all its terms (t1, t2, t3, Ising SOC, mu_Ta) and J_CoTa; t_perp = V = 0
  C2B_TaB          as C2_TaA but with layer B instead of A (opposite Ising SOC, other Co-neighbour geometry)
  C2a_TaA_noJCoTa  as C2_TaA with J_CoTa = 0 (Ta layer decoupled from the texture: control)
  C3_TaAB          both Ta layers with J_CoTa; t_perp = 0, V_CoTa = 0
  C4_tperp<t>      C3 + t_perp = 0.016, 0.033, 0.049, 0.065 eV (V_CoTa = 0)
  C5_V<v>          C3 + V_CoTa = 0.0175, 0.035, 0.0525, 0.07 eV (t_perp = 0), with
                   mu_Co(V) = 2.545 t_Co + kappa V^2 (kappa = 3.01 eV^-1; = MU_CO_DRESSED at V = 0.07), so the
                   dressed Co level (gamma-pocket filling) stays fixed and only the hybridization itself changes
  C1_Co_JCo<J>     C1 with J_Co = 0.014 and 0.056 eV (half and twice 0.028): link between peaks and J_Co
mu_Co = 2.545 t_Co (the Co-only fit of Luo et al.) whenever V_CoTa = 0. The full model (t_perp = 0.065,
V_CoTa = 0.07, mu_Co = -0.0957) is Job 6 at h = 40 T, chi = 100; investigation8_plot.py compares against it.
With V_CoTa = 0 the Hamiltonian is block diagonal (Co | Ta A | Ta B; t_perp couples only A and B), so the
conductivity is a sum over channels: C1, C2_TaA and C2B_TaB give the Co, Ta-A and Ta-B channels separately.
A removed Ta layer has its rows and columns cleared in H, Vx, Vy and an on-site energy of +50 eV (empty).

15 tasks * 17 CPUs = 255 CPUs (<= 300). Memory: 15 workers x 2.4 GB (measured at L=30) = ~36 GB of 60 GB.
Output per task (Job 1 JSON schema + n_Ta_per_site / n_Co_per_site per theta; metadata.mu_Co, ta_layers):
  /home/amsalda/Co3rd_Ta_S2/investigations/old_investigations_named_jobs/job8_construction_results_<TAG>/Job8_<variant>_broken_3Q_eta0.015_h40.0_chi100/
Plot with investigation8_plot.py.
"""

# --- Setup SLURM Worker and Thread Allocation BEFORE NUMPY ---
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.linalg import eigh
from pathlib import Path
import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)  # canonical_params.py lives in the repository root
from canonical_params import T_PERP, V_COTA, TAG, MU_CO_DRESSED  # canonical t_perp / V_CoTa (canonical_params.py)

total_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 17))
# Hard-cap workers to 15 to prevent 60GB OOM crashes (15 * ~3GB = ~45GB)
num_workers = min(max(int(total_cpus - 2), 1), 15)
print(f"Worker number set to {num_workers} ; for {total_cpus} CPUs", flush=True)

# --- Global Lattice Parameters ---
L = 30
N_cells = L * L
N_Ta_sites = 2 * N_cells
N_Co_sites = N_cells // 3
N_sites = N_Ta_sites + N_Co_sites
N_states = 2 * N_sites

a = 1.0
A_sys = N_cells * (np.sqrt(3.0) / 2.0) * a ** 2

# --- Baseline Electronic Constants (All Fixed Unless Ablated Below) ---
BASE_PARAMS = {
    "t_Ta_intra": 0.7,
    "t2_Ta_intra": 0.05 * 0.7,     # 0.035 eV
    "t3_Ta_intra": 0.15 * 0.7,     # 0.105 eV
    "t_Ta_inter": T_PERP,          # canonical bare Ta-Ta hopping (canonical_params.py; 0.065 eV)
    "lambda_soc": 0.2,
    "mu_Ta": 2.5 * 0.7,            # 1.75 eV
    "t_Co": -0.062 * 0.7,          # -0.0434 eV
    "J_Co": 0.04 * 0.7,            # 0.028 eV
    "mu_Co": 2.545 * (-0.062 * 0.7),
    "V_CoTa": V_COTA,              # canonical Co-Ta hybridization (canonical_params.py; 0.07 eV, chosen 2026-12-07)
    "J_CoTa": 10.0 * (0.04 * 0.7), # 0.280 eV (explicitly decoupled from J_Co so no_J_Co keeps J_CoTa fixed!)
}

# --- Job 8: construction ladder at the flagship canting point h = 40 T, chi = 100 ---
MU_CO_PAPER = 2.545 * BASE_PARAMS["t_Co"]                              # -0.11045 eV (Co-only fit, V = 0)
KAPPA_CO = (MU_CO_DRESSED - MU_CO_PAPER) / V_COTA ** 2                  # 3.01 eV^-1: dressed level fixed vs V
NO_V = {"V_CoTa": 0.0, "t_Ta_inter": 0.0, "mu_Co": MU_CO_PAPER}
TPERP_STEPS = [round(f * T_PERP, 6) for f in (0.25, 0.5, 0.75, 1.0)]   # 0.01625 ... 0.065 eV
V_STEPS = [round(f * V_COTA, 6) for f in (0.25, 0.5, 0.75, 1.0)]       # 0.0175 ... 0.07 eV
ABLATION_OVERRIDES = {
    "C1_Co":           dict(NO_V, ta_layers="", J_CoTa=0.0),
    "C2_TaA":          dict(NO_V, ta_layers="A"),
    "C2B_TaB":         dict(NO_V, ta_layers="B"),
    "C2a_TaA_noJCoTa": dict(NO_V, ta_layers="A", J_CoTa=0.0),
    "C3_TaAB":         dict(NO_V, ta_layers="AB"),
}
for t in TPERP_STEPS:
    ABLATION_OVERRIDES[f"C4_tperp{t:g}"] = dict(NO_V, ta_layers="AB", t_Ta_inter=t)
for v in V_STEPS:
    ABLATION_OVERRIDES[f"C5_V{v:g}"] = dict(NO_V, ta_layers="AB", V_CoTa=v, mu_Co=MU_CO_PAPER + KAPPA_CO * v * v)
for j in (0.014, 0.056):
    ABLATION_OVERRIDES[f"C1_Co_JCo{j:g}"] = dict(NO_V, ta_layers="", J_CoTa=0.0, J_Co=j)
ALL_TASKS = [(name, 40.0, 100.0) for name in ABLATION_OVERRIDES]       # 15 tasks, #SBATCH --array=1-15

# --- Transport & Angle Parameters ---
eta_0 = 0.015
tes_to_ev = 0.00011576
clockwise_sample_rotation = True
cfg_type = "broken_3Q"
phi_deg_vals = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
num_thetas_half = 45  # Exact 4-deg step on [0, 180) -> mirrored identically to [180, 360)

task_id_str = os.environ.get("SLURM_ARRAY_TASK_ID", "1")
try:
    task_id = int(task_id_str)
except ValueError:
    task_id = 1

if task_id < 1 or task_id > len(ALL_TASKS):
    print(f"SLURM_ARRAY_TASK_ID={task_id} out of range [1, {len(ALL_TASKS)}]. Exiting.", flush=True)
    sys.exit(0)

assigned_variant, assigned_h, assigned_chi = ALL_TASKS[task_id - 1]
chi_label = f"{int(assigned_chi)}" if float(assigned_chi).is_integer() else f"{assigned_chi}"

# Assemble active Hamiltonian parameters for this task
ACTIVE_PARAMS = dict(BASE_PARAMS)
ACTIVE_PARAMS.update(ABLATION_OVERRIDES[assigned_variant])

out_root = Path(f"/home/amsalda/Co3rd_Ta_S2/investigations/old_investigations_named_jobs/job8_construction_results_{TAG}")
out_dir = out_root / f"Job8_{assigned_variant}_{cfg_type}_eta{eta_0}_h{assigned_h}_chi{chi_label}"
out_dir.mkdir(parents=True, exist_ok=True)
run_name_0 = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

print(
    f"Job 8 Task {task_id}/{len(ALL_TASKS)}: variant={assigned_variant} | "
    f"h={assigned_h}T | chi={chi_label} | overrides={ABLATION_OVERRIDES[assigned_variant]}",
    flush=True
)

# --- Lattice Vectors & Superlattice Mapping ---
a1 = np.array([a, 0.0])
a2 = np.array([0.5 * a, np.sqrt(3.0) * a / 2.0])

d_Ta_A = np.array([0.0, 0.0])
d_Ta_B = np.array([0.5 * a, a / (2.0 * np.sqrt(3.0))])
d_Co = np.array([0.0, a / np.sqrt(3.0)])

co_idx_map = {}
co_counter = 0
for n1 in range(L):
    for n2 in range(L):
        if (n1 - n2) % 3 == 0:
            co_idx_map[(n1, n2)] = co_counter
            co_counter += 1

CO_UP_TRIANGLES = np.array([
    (idx0,
     co_idx_map[((n1 + 1) % L, (n2 + 1) % L)],
     co_idx_map[((n1 - 1) % L, (n2 + 2) % L)])
    for (n1, n2), idx0 in co_idx_map.items()
], dtype=int)

TA_A_INDICES = np.arange(0, N_Ta_sites, 2, dtype=int)
TA_B_INDICES = np.arange(1, N_Ta_sites, 2, dtype=int)
TA_SLICES = (slice(0, N_Ta_sites), slice(N_sites, N_sites + N_Ta_sites))
CO_SLICES = (slice(N_Ta_sites, N_sites), slice(N_sites + N_Ta_sites, 2 * N_sites))


def band_filling(evecs, evals, row_slices, n_norm):
    """T=0 electrons per site on the given rows (slices are views: no large copies)."""
    w = np.zeros(evecs.shape[1])
    for sl in row_slices:
        blk = evecs[sl, :]
        w += np.sum(blk.real ** 2 + blk.imag ** 2, axis=0)
    return float(np.sum(w[evals < 0.0]) / n_norm)


def get_ta_index(n1, n2, sub):
    return ((n1 % L) * L + (n2 % L)) * 2 + sub


def get_co_index(n1, n2):
    return N_Ta_sites + co_idx_map[(n1 % L, n2 % L)]


def add_directed_hop(H_mat, Vx_mat, Vy_mat, i, j, val, dx, dy):
    H_mat[i, j] += val
    Vx_mat[i, j] += 1j * val * dx
    Vy_mat[i, j] += 1j * val * dy


# =============================================================================
# PRISTINE 3Q SPIN GENERATION, CANTING & CLASSICAL SPIN DIAGNOSTICS
# =============================================================================

def generate_pristine_broken_3Q(L_size):
    N_co = (L_size * L_size) // 3
    spins = np.zeros((N_co, 3))
    for n1 in range(L_size):
        for n2 in range(L_size):
            if (n1 - n2) % 3 == 0:
                idx = co_idx_map[(n1, n2)]
                x = (2 * n1 + n2) // 3
                y = (-n1 + n2) // 3
                spins[idx] = [
                    ((-1) ** x) / np.sqrt(3.0),
                    ((-1) ** y) / np.sqrt(3.0),
                    ((-1) ** (x + y)) / np.sqrt(3.0),
                ]
    return spins


def cant_spins_to_theta(base_spins, theta, chi_val, h_mag):
    theta_eff = -theta if clockwise_sample_rotation else theta
    h_hat = np.array([np.cos(theta_eff), np.sin(theta_eff), 0.0])
    proj = np.dot(base_spins, chi_val * h_mag * h_hat)
    S_ = base_spins + proj[:, np.newaxis] * h_hat[np.newaxis, :]
    norms = np.linalg.norm(S_, axis=1, keepdims=True)
    return S_ / np.where(norms == 0, 1.0, norms)


def compute_co_spin_stats(base_spins, current_spins):
    mean_S = np.mean(current_spins, axis=0)
    rms_S = np.sqrt(np.mean(current_spins ** 2, axis=0))
    dots = np.clip(np.sum(base_spins * current_spins, axis=1), -1.0, 1.0)
    ang = np.rad2deg(np.arccos(dots))

    Si = current_spins[CO_UP_TRIANGLES[:, 0]]
    Sj = current_spins[CO_UP_TRIANGLES[:, 1]]
    Sk = current_spins[CO_UP_TRIANGLES[:, 2]]
    chi_sc = float(np.mean(np.sum(Si * np.cross(Sj, Sk), axis=1)))

    return {
        "co_net_Sx": float(mean_S[0]),
        "co_net_Sy": float(mean_S[1]),
        "co_net_Sz": float(mean_S[2]),
        "co_rms_Sx": float(rms_S[0]),
        "co_rms_Sy": float(rms_S[1]),
        "co_rms_Sz": float(rms_S[2]),
        "scalar_chirality": chi_sc,
        "mean_cant_angle_deg": float(np.mean(ang)),
        "max_cant_angle_deg": float(np.max(ang)),
    }


BASE_SPINS = generate_pristine_broken_3Q(L)


# =============================================================================
# HAMILTONIAN BUILDER (PARAMETRIZED FOR CLEAN ABLATION; NO ZEEMAN, NO RASHBA)
# =============================================================================

def build_electronic_matrices(spins, P):
    t1 = P["t_Ta_intra"]
    t2 = P["t2_Ta_intra"]
    t3 = P["t3_Ta_intra"]
    t_inter = P["t_Ta_inter"]
    lam_soc = P["lambda_soc"]
    mu_Ta = P["mu_Ta"]
    t_Co = P["t_Co"]
    J_Co = P["J_Co"]
    mu_Co = P["mu_Co"]
    V_CoTa = P["V_CoTa"]
    J_CoTa = P["J_CoTa"]

    H = np.zeros((N_states, N_states), dtype=np.complex128)
    Vx = np.zeros((N_states, N_states), dtype=np.complex128)
    Vy = np.zeros((N_states, N_states), dtype=np.complex128)

    for n1 in range(L):
        for n2 in range(L):
            i_Ta_A = get_ta_index(n1, n2, 0)
            i_Ta_B = get_ta_index(n1, n2, 1)

            H[i_Ta_A, i_Ta_A] += -mu_Ta
            H[i_Ta_B, i_Ta_B] += -mu_Ta
            H[i_Ta_A + N_sites, i_Ta_A + N_sites] += -mu_Ta
            H[i_Ta_B + N_sites, i_Ta_B + N_sites] += -mu_Ta

            if t_inter != 0.0:
                for dn1, dn2 in [(0, 0), (-1, 0), (0, -1)]:
                    nb = get_ta_index(n1 + dn1, n2 + dn2, 1)
                    dr = dn1 * a1 + dn2 * a2 + d_Ta_B - d_Ta_A
                    add_directed_hop(H, Vx, Vy, i_Ta_A, nb, -t_inter, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nb, i_Ta_A, -t_inter, -dr[0], -dr[1])
                    add_directed_hop(H, Vx, Vy, i_Ta_A + N_sites, nb + N_sites, -t_inter, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nb + N_sites, i_Ta_A + N_sites, -t_inter, -dr[0], -dr[1])

            # Ta Layer A NN (+ Ising SOC)
            for (dn1, dn2), sign in [((1, 0), 1), ((0, 1), -1), ((-1, 1), 1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                dr = dn1 * a1 + dn2 * a2
                term_up = -t1 + 1j * sign * lam_soc
                term_down = -t1 - 1j * sign * lam_soc
                add_directed_hop(H, Vx, Vy, i_Ta_A, nn, term_up, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn, i_Ta_A, np.conj(term_up), -dr[0], -dr[1])
                add_directed_hop(H, Vx, Vy, i_Ta_A + N_sites, nn + N_sites, term_down, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_A + N_sites, np.conj(term_down), -dr[0], -dr[1])

            if t2 != 0.0:
                for dn1, dn2 in [(1, 1), (-1, 2), (2, -1)]:
                    nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                    dr = dn1 * a1 + dn2 * a2
                    add_directed_hop(H, Vx, Vy, i_Ta_A, nn, -t2, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn, i_Ta_A, -t2, -dr[0], -dr[1])
                    add_directed_hop(H, Vx, Vy, i_Ta_A + N_sites, nn + N_sites, -t2, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_A + N_sites, -t2, -dr[0], -dr[1])

            if t3 != 0.0:
                for dn1, dn2 in [(2, 0), (0, 2), (-2, 2)]:
                    nn = get_ta_index(n1 + dn1, n2 + dn2, 0)
                    dr = dn1 * a1 + dn2 * a2
                    add_directed_hop(H, Vx, Vy, i_Ta_A, nn, -t3, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn, i_Ta_A, -t3, -dr[0], -dr[1])
                    add_directed_hop(H, Vx, Vy, i_Ta_A + N_sites, nn + N_sites, -t3, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_A + N_sites, -t3, -dr[0], -dr[1])

            # Ta Layer B NN (+ Opposite Ising SOC)
            for (dn1, dn2), sign in [((1, 0), -1), ((0, 1), 1), ((-1, 1), -1)]:
                nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                dr = dn1 * a1 + dn2 * a2
                term_up = -t1 + 1j * sign * lam_soc
                term_down = -t1 - 1j * sign * lam_soc
                add_directed_hop(H, Vx, Vy, i_Ta_B, nn, term_up, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn, i_Ta_B, np.conj(term_up), -dr[0], -dr[1])
                add_directed_hop(H, Vx, Vy, i_Ta_B + N_sites, nn + N_sites, term_down, dr[0], dr[1])
                add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_B + N_sites, np.conj(term_down), -dr[0], -dr[1])

            if t2 != 0.0:
                for dn1, dn2 in [(1, 1), (-1, 2), (2, -1)]:
                    nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                    dr = dn1 * a1 + dn2 * a2
                    add_directed_hop(H, Vx, Vy, i_Ta_B, nn, -t2, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn, i_Ta_B, -t2, -dr[0], -dr[1])
                    add_directed_hop(H, Vx, Vy, i_Ta_B + N_sites, nn + N_sites, -t2, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_B + N_sites, -t2, -dr[0], -dr[1])

            if t3 != 0.0:
                for dn1, dn2 in [(2, 0), (0, 2), (-2, 2)]:
                    nn = get_ta_index(n1 + dn1, n2 + dn2, 1)
                    dr = dn1 * a1 + dn2 * a2
                    add_directed_hop(H, Vx, Vy, i_Ta_B, nn, -t3, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn, i_Ta_B, -t3, -dr[0], -dr[1])
                    add_directed_hop(H, Vx, Vy, i_Ta_B + N_sites, nn + N_sites, -t3, dr[0], dr[1])
                    add_directed_hop(H, Vx, Vy, nn + N_sites, i_Ta_B + N_sites, -t3, -dr[0], -dr[1])

            if (n1 - n2) % 3 == 0:
                i_Co = get_co_index(n1, n2)
                i_co_mc = co_idx_map[(n1 % L, n2 % L)]
                Sx, Sy, Sz = spins[i_co_mc]

                if t_Co != 0.0:
                    neighbors_Co = [(1, 1), (-1, -1), (-1, 2), (1, -2), (2, -1), (-2, 1)]
                    for dn1, dn2 in neighbors_Co:
                        nn_Co = get_co_index(n1 + dn1, n2 + dn2)
                        dr = dn1 * a1 + dn2 * a2
                        add_directed_hop(H, Vx, Vy, i_Co, nn_Co, -t_Co, dr[0], dr[1])
                        add_directed_hop(H, Vx, Vy, i_Co + N_sites, nn_Co + N_sites, -t_Co, dr[0], dr[1])

                # Keep Co chemical potential on diagonal (or shift far away if Co block fully decoupled)
                co_diag = -mu_Co if (t_Co != 0.0 or V_CoTa != 0.0 or J_Co != 0.0) else 50.0
                H[i_Co, i_Co] += -J_Co * Sz + co_diag
                H[i_Co + N_sites, i_Co + N_sites] += J_Co * Sz + co_diag
                if J_Co != 0.0:
                    H[i_Co, i_Co + N_sites] += -J_Co * (Sx - 1j * Sy)
                    H[i_Co + N_sites, i_Co] += -J_Co * (Sx + 1j * Sy)

                neighbors_Ta_Co = [(0, 0, 0), (-1, 1, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 1), (-1, 1, 1)]
                for dn1, dn2, sub in neighbors_Ta_Co:
                    nn_Ta = get_ta_index(n1 + dn1, n2 + dn2, sub)
                    if V_CoTa != 0.0:
                        d_sub = d_Ta_A if sub == 0 else d_Ta_B
                        dr = dn1 * a1 + dn2 * a2 + d_sub - d_Co
                        add_directed_hop(H, Vx, Vy, i_Co, nn_Ta, -V_CoTa, dr[0], dr[1])
                        add_directed_hop(H, Vx, Vy, nn_Ta, i_Co, -V_CoTa, -dr[0], -dr[1])
                        add_directed_hop(H, Vx, Vy, i_Co + N_sites, nn_Ta + N_sites, -V_CoTa, dr[0], dr[1])
                        add_directed_hop(H, Vx, Vy, nn_Ta + N_sites, i_Co + N_sites, -V_CoTa, -dr[0], -dr[1])

                    if J_CoTa != 0.0:
                        H[nn_Ta, nn_Ta] += -J_CoTa * Sz
                        H[nn_Ta + N_sites, nn_Ta + N_sites] += J_CoTa * Sz
                        H[nn_Ta, nn_Ta + N_sites] += -J_CoTa * (Sx - 1j * Sy)
                        H[nn_Ta + N_sites, nn_Ta] += -J_CoTa * (Sx + 1j * Sy)

    return H, Vx, Vy


TA_LAYER_ROWS = {"A": np.arange(0, N_Ta_sites, 2), "B": np.arange(1, N_Ta_sites, 2)}
REMOVED_LAYER_ONSITE = 50.0  # eV, far above E_F: the removed layer is empty and carries no current


def build_construction_matrices(spins, P):
    """build_electronic_matrices, then remove the Ta layers not listed in P["ta_layers"] ("AB", "A", "B" or ""):
    their rows and columns in H, Vx, Vy are cleared (no hopping, no SOC, no J_CoTa, no t_perp, no V_CoTa to them)
    and their on-site energy is set to REMOVED_LAYER_ONSITE."""
    H, Vx, Vy = build_electronic_matrices(spins, P)
    keep = P.get("ta_layers", "AB")
    for layer, rows in TA_LAYER_ROWS.items():
        if layer in keep:
            continue
        idx = np.concatenate([rows, rows + N_sites])
        for M in (H, Vx, Vy):
            M[idx, :] = 0.0
            M[:, idx] = 0.0
        H[idx, idx] = REMOVED_LAYER_ONSITE
    return H, Vx, Vy


# =============================================================================
# T=0 KUBO CHARGE, SPIN-CURRENT & EDELSTEIN SOLVER (MEMORY-SAFE)
# =============================================================================

def apply_pauli_to_states(U, axis):
    """Apply Pauli matrix sigma_{x,y,z} to spinor matrix U of shape (2*N_sites, M)."""
    out = np.empty_like(U)
    if axis == "z":
        out[:N_sites, :] = U[:N_sites, :]
        out[N_sites:, :] = -U[N_sites:, :]
    elif axis == "x":
        out[:N_sites, :] = U[N_sites:, :]
        out[N_sites:, :] = U[:N_sites, :]
    elif axis == "y":
        out[:N_sites, :] = -1j * U[N_sites:, :]
        out[N_sites:, :] = 1j * U[:N_sites, :]
    return out


def compute_kubo_and_spin_zero_T(evals, evecs, Vx, Vy, eta, A_sys):
    # --- 1. Full Charge Conductivity Tensor (Identical to main_2.py) ---
    Vx_eig = evecs.conj().T @ Vx @ evecs
    Vy_eig = evecs.conj().T @ Vy @ evecs

    occ = evals < 0.0
    unocc = evals >= 0.0

    E_occ = evals[occ]
    E_unocc = evals[unocc]
    Vx_nm = Vx_eig[np.ix_(occ, unocc)]
    Vy_mn = Vy_eig[np.ix_(unocc, occ)]

    dE = E_occ[:, None] - E_unocc[None, :]
    sigma_xy_anti = -(4.0 * np.pi / A_sys) * np.sum(
        np.imag(Vx_nm * Vy_mn.T) / (dE ** 2 + eta ** 2)
    )

    L_n = eta / (evals ** 2 + eta ** 2)
    L_outer = L_n[:, None] * L_n[None, :]

    sigma_xx = (2.0 / A_sys) * np.sum((np.abs(Vx_eig) ** 2) * L_outer)
    sigma_yy = (2.0 / A_sys) * np.sum((np.abs(Vy_eig) ** 2) * L_outer)
    sigma_xy_sym = (2.0 / A_sys) * np.sum(np.real(Vx_eig * Vy_eig.conj()) * L_outer)

    # Free large 4200x4200 matrices before spin-tensor computation to keep peak RAM low
    del Vx_eig, Vy_eig, Vx_nm, Vy_mn, dE, L_outer

    # --- 2. Equilibrium Electron Spin Polarization & DOS at E_F = 0 ---
    L_sum = float(np.sum(L_n))
    L_norm = L_n / max(L_sum, 1e-30)

    psi_up = evecs[:N_sites, :]
    psi_dn = evecs[N_sites:, :]

    # Site-resolved local electron density & spin vector at E_F
    n_j_up = (np.abs(psi_up) ** 2) @ L_norm
    n_j_dn = (np.abs(psi_dn) ** 2) @ L_norm
    n_j_tot = n_j_up + n_j_dn
    cross_j = (psi_up.conj() * psi_dn) @ L_norm

    s_j_x = 2.0 * np.real(cross_j)
    s_j_y = 2.0 * np.imag(cross_j)
    s_j_z = n_j_up - n_j_dn

    # Per-site normalized spin polarization vector p_j = s_j / n_j (dimensionless in [-1, 1])
    safe_n = np.where(n_j_tot > 1e-18, n_j_tot, 1.0)
    p_j_x = np.where(n_j_tot > 1e-18, s_j_x / safe_n, 0.0)
    p_j_y = np.where(n_j_tot > 1e-18, s_j_y / safe_n, 0.0)
    p_j_z = np.where(n_j_tot > 1e-18, s_j_z / safe_n, 0.0)

    dos_EF = float(L_sum / (np.pi * A_sys))
    w_ta_tot = float(np.sum(n_j_tot[:N_Ta_sites]))
    w_co_tot = float(np.sum(n_j_tot[N_Ta_sites:]))

    # Weighted local RMS polarization: sqrt( sum_j n_j * p_{j,a}^2 / sum_j n_j )
    def weighted_rms(p_arr, w_arr):
        w_s = float(np.sum(w_arr))
        if w_s < 1e-18:
            return 0.0
        return float(np.sqrt(np.sum(w_arr * (p_arr ** 2)) / w_s))

    eq_spin = {
        "dos_EF": dos_EF,
        "dos_Ta_EF": dos_EF * w_ta_tot,
        "dos_Co_EF": dos_EF * w_co_tot,
        # T=0 band filling (electrons per site, both spins): tracks Lifshitz transitions vs t_perp
        "n_Ta_per_site": band_filling(evecs, evals, TA_SLICES, N_Ta_sites),
        "n_Co_per_site": band_filling(evecs, evals, CO_SLICES, N_Co_sites),
        # Uniform (net) Fermi-level electron polarization in [-1, 1]
        "el_net_Sx": float(np.sum(s_j_x)),
        "el_net_Sy": float(np.sum(s_j_y)),
        "el_net_Sz": float(np.sum(s_j_z)),
        "el_ta_net_Sx": float(np.sum(s_j_x[:N_Ta_sites]) / max(w_ta_tot, 1e-18)),
        "el_ta_net_Sy": float(np.sum(s_j_y[:N_Ta_sites]) / max(w_ta_tot, 1e-18)),
        "el_ta_net_Sz": float(np.sum(s_j_z[:N_Ta_sites]) / max(w_ta_tot, 1e-18)),
        # Local density-weighted RMS polarization (captures staggered x, y tilting at B=0!)
        "el_rms_Sx": weighted_rms(p_j_x, n_j_tot),
        "el_rms_Sy": weighted_rms(p_j_y, n_j_tot),
        "el_rms_Sz": weighted_rms(p_j_z, n_j_tot),
        "el_ta_rms_Sx": weighted_rms(p_j_x[:N_Ta_sites], n_j_tot[:N_Ta_sites]),
        "el_ta_rms_Sy": weighted_rms(p_j_y[:N_Ta_sites], n_j_tot[:N_Ta_sites]),
        "el_ta_rms_Sz": weighted_rms(p_j_z[:N_Ta_sites], n_j_tot[:N_Ta_sites]),
        "el_co_rms_Sx": weighted_rms(p_j_x[N_Ta_sites:], n_j_tot[N_Ta_sites:]),
        "el_co_rms_Sy": weighted_rms(p_j_y[N_Ta_sites:], n_j_tot[N_Ta_sites:]),
        "el_co_rms_Sz": weighted_rms(p_j_z[N_Ta_sites:], n_j_tot[N_Ta_sites:]),
    }

    # --- 3. Current-Driven Spin Conductivities & Edelstein Susceptibilities (Active Fermi Window) ---
    act = np.where(np.abs(evals) < 20.0 * eta)[0]
    if len(act) < 20:
        act = np.argsort(np.abs(evals))[:min(60, len(evals))]

    U = evecs[:, act]
    L_act = L_n[act]
    LL = L_act[:, None] * L_act[None, :]

    Wx = Vx @ U
    Wy = Vy @ U
    Vx_a = U.conj().T @ Wx
    Vy_a = U.conj().T @ Wy

    # Crystal-frame spin-current conductivity tensors sigma^{S_mu}_{alpha, beta} (2x2 per mu)
    # and Edelstein susceptibilities chi^{bulk/A}_{mu, beta} (2-vector per mu)
    spin_curr_cryst = {}
    edel_bulk_cryst = {}
    edel_layA_cryst = {}

    UA_up = U[TA_A_INDICES, :]
    UA_dn = U[N_sites + TA_A_INDICES, :]
    UpDn_A = UA_up.conj().T @ UA_dn
    S_layA_mats = {
        "x": UpDn_A + UpDn_A.conj().T,
        "y": -1j * (UpDn_A - UpDn_A.conj().T),
        "z": UA_up.conj().T @ UA_up - UA_dn.conj().T @ UA_dn,
    }

    for mu in ("x", "y", "z"):
        SU = apply_pauli_to_states(U, mu)
        S_bulk_a = U.conj().T @ SU
        S_A_a = S_layA_mats[mu]

        # Exact symmetrized spin-current operators J_alpha^{S_mu} = 0.5 * {V_alpha, sigma_mu}
        Jx_S = 0.5 * (Wx.conj().T @ SU + SU.conj().T @ Wx)
        Jy_S = 0.5 * (Wy.conj().T @ SU + SU.conj().T @ Wy)

        s_xx = (2.0 / A_sys) * float(np.sum(np.real(Jx_S * Vx_a.conj()) * LL))
        s_xy = (2.0 / A_sys) * float(np.sum(np.real(Jx_S * Vy_a.conj()) * LL))
        s_yx = (2.0 / A_sys) * float(np.sum(np.real(Jy_S * Vx_a.conj()) * LL))
        s_yy = (2.0 / A_sys) * float(np.sum(np.real(Jy_S * Vy_a.conj()) * LL))
        spin_curr_cryst[mu] = np.array([[s_xx, s_xy], [s_yx, s_yy]], dtype=float)

        # Fermi-surface Edelstein response delta<S_mu> / E_beta
        eb_x = (2.0 / A_sys) * float(np.sum(np.real(S_bulk_a * Vx_a.conj()) * LL))
        eb_y = (2.0 / A_sys) * float(np.sum(np.real(S_bulk_a * Vy_a.conj()) * LL))
        edel_bulk_cryst[mu] = np.array([eb_x, eb_y], dtype=float)

        eA_x = (2.0 / A_sys) * float(np.sum(np.real(S_A_a * Vx_a.conj()) * LL))
        eA_y = (2.0 / A_sys) * float(np.sum(np.real(S_A_a * Vy_a.conj()) * LL))
        edel_layA_cryst[mu] = np.array([eA_x, eA_y], dtype=float)

    charge_cryst = (float(sigma_xx), float(sigma_yy), float(sigma_xy_sym), float(sigma_xy_anti))
    return charge_cryst, eq_spin, spin_curr_cryst, edel_bulk_cryst, edel_layA_cryst


def evaluate_rotated_all(charge_cryst, eq_spin, spin_curr_cryst, edel_bulk_cryst, edel_layA_cryst, co_stats, phi_deg):
    sxx, syy, sxy_sym, sxy_anti = charge_cryst
    phi_rad = np.deg2rad(phi_deg)
    c, s = np.cos(phi_rad), np.sin(phi_rad)
    R = np.array([[c, s], [-s, c]])

    sigma_cryst = np.array([
        [sxx, sxy_sym + sxy_anti],
        [sxy_sym - sxy_anti, syy]
    ])
    sigma_rot = R @ sigma_cryst @ R.T
    det = float(np.linalg.det(sigma_rot))
    rho_rot = np.linalg.inv(sigma_rot) if abs(det) > 1e-24 else np.linalg.pinv(sigma_rot)

    # Rotate spatial axes of spin-current tensors & project spin (x, y) into (par, perp)
    sc_spatial = {mu: R @ spin_curr_cryst[mu] @ R.T for mu in ("x", "y", "z")}
    sc_par_spin = c * sc_spatial["x"] + s * sc_spatial["y"]
    sc_perp_spin = -s * sc_spatial["x"] + c * sc_spatial["y"]
    sc_z_spin = sc_spatial["z"]

    # Rotate Edelstein vectors for electric field along current axis (index 0 after R)
    eb_Epar = {mu: float((R @ edel_bulk_cryst[mu])[0]) for mu in ("x", "y", "z")}
    eA_Epar = {mu: float((R @ edel_layA_cryst[mu])[0]) for mu in ("x", "y", "z")}

    # Rotate net equilibrium spin vectors into current frame (par, perp, z)
    el_net_par = c * eq_spin["el_net_Sx"] + s * eq_spin["el_net_Sy"]
    el_net_perp = -s * eq_spin["el_net_Sx"] + c * eq_spin["el_net_Sy"]
    co_net_par = c * co_stats["co_net_Sx"] + s * co_stats["co_net_Sy"]
    co_net_perp = -s * co_stats["co_net_Sx"] + c * co_stats["co_net_Sy"]

    out = {
        "sigma_xx": float(sigma_rot[0, 0]),
        "sigma_yy": float(sigma_rot[1, 1]),
        "sigma_xy": float(sigma_rot[0, 1]),
        "sigma_yx": float(sigma_rot[1, 0]),
        "sigma_xy_sym": float(0.5 * (sigma_rot[0, 1] + sigma_rot[1, 0])),
        "sigma_xy_anti": float(0.5 * (sigma_rot[0, 1] - sigma_rot[1, 0])),
        "rho_xx": float(rho_rot[0, 0]),
        "rho_yy": float(rho_rot[1, 1]),
        "rho_xy": float(rho_rot[0, 1]),
        "rho_yx": float(rho_rot[1, 0]),
        "rho_xy_sym": float(0.5 * (rho_rot[0, 1] + rho_rot[1, 0])),
        "rho_xy_anti": float(0.5 * (rho_rot[0, 1] - rho_rot[1, 0])),
        # Current-frame net spins
        "el_net_Spar": float(el_net_par),
        "el_net_Sperp": float(el_net_perp),
        "co_net_Spar": float(co_net_par),
        "co_net_Sperp": float(co_net_perp),
        # Current-driven spin-polarized longitudinal current (par,par) & transverse Spin Hall (perp,par)
        "sc_parpar_Spar": float(sc_par_spin[0, 0]),
        "sc_parpar_Sperp": float(sc_perp_spin[0, 0]),
        "sc_parpar_Sz": float(sc_z_spin[0, 0]),
        "sc_perppar_Spar": float(sc_par_spin[1, 0]),
        "sc_perppar_Sperp": float(sc_perp_spin[1, 0]),
        "sc_perppar_Sz": float(sc_z_spin[1, 0]),
        # Current-induced Edelstein polarization (bulk & Layer A) for E || current (phi)
        "edel_bulk_Spar": float(c * eb_Epar["x"] + s * eb_Epar["y"]),
        "edel_bulk_Sperp": float(-s * eb_Epar["x"] + c * eb_Epar["y"]),
        "edel_bulk_Sz": float(eb_Epar["z"]),
        "edel_layA_Spar": float(c * eA_Epar["x"] + s * eA_Epar["y"]),
        "edel_layA_Sperp": float(-s * eA_Epar["x"] + c * eA_Epar["y"]),
        "edel_layA_Sz": float(eA_Epar["z"]),
    }
    out.update(eq_spin)
    out.update(co_stats)
    return out


# =============================================================================
# MULTIPROCESSING WORKER (1 THETA AT A TIME; 3 DIAGS PER WORKER)
# =============================================================================

def run_single_theta(theta):
    h_mag = assigned_h * tes_to_ev
    deg = theta * 180.0 / np.pi
    print(f"[Worker Start] {assigned_variant} | h={assigned_h}T | chi={chi_label} | Theta={deg:5.1f} deg", flush=True)

    current_spins = cant_spins_to_theta(BASE_SPINS, theta, assigned_chi, h_mag)
    co_stats = compute_co_spin_stats(BASE_SPINS, current_spins)

    H, Vx, Vy = build_construction_matrices(current_spins, ACTIVE_PARAMS)
    evals, evecs = eigh(H)

    charge_cryst, eq_spin, sc_cryst, eb_cryst, eA_cryst = compute_kubo_and_spin_zero_T(
        evals, evecs, Vx, Vy, eta_0, A_sys
    )

    phi_results = {}
    for phi_deg in phi_deg_vals:
        phi_results[phi_deg] = evaluate_rotated_all(
            charge_cryst, eq_spin, sc_cryst, eb_cryst, eA_cryst, co_stats, phi_deg
        )

    d0 = phi_results[0.0]
    print(
        f"[Worker Done]  {assigned_variant} | h={assigned_h}T | chi={chi_label} | Theta={deg:5.1f} deg | "
        f"rho_xx={d0['rho_xx']:.5f} | <Sz>={d0['el_net_Sz']:+.4f} | "
        f"TaRMS=({d0['el_ta_rms_Sx']:.3f},{d0['el_ta_rms_Sy']:.3f},{d0['el_ta_rms_Sz']:.3f})",
        flush=True
    )
    return theta, phi_results


if __name__ == "__main__":
    params_file = out_dir / "parameters.txt"
    with open(params_file, "w") as f:
        f.write(f"=== Job 8 (AMR): construction ladder ({assigned_variant}, {cfg_type}) ===\n")
        f.write(f"Timestamp: {run_name_0}\n")
        f.write(f"h_tesla={assigned_h}, chi={assigned_chi}, eta_0={eta_0}, L={L}\n")
        f.write(f"Rashba=0.0, Electronic_Zeeman=0.0\n")
        f.write(f"Overrides: {ABLATION_OVERRIDES[assigned_variant]}\n")
        f.write("Active Hamiltonian Parameters:\n")
        for k, v in ACTIVE_PARAMS.items():
            f.write(f"  {k} = {v}\n")

    theta_vals_half = np.linspace(0.0, np.pi, num_thetas_half, endpoint=False)
    results_by_phi = {phi: {} for phi in phi_deg_vals}

    completed = 0
    total_jobs = len(theta_vals_half)
    print(
        f"STARTING JOB 8 EXECUTOR | Task {task_id}/{len(ALL_TASKS)} | {assigned_variant} | "
        f"h={assigned_h}T | chi={chi_label} | Unique Angles={total_jobs}",
        flush=True
    )

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(run_single_theta, th) for th in theta_vals_half]
        for future in concurrent.futures.as_completed(futures):
            completed += 1
            try:
                res_theta, res_phi_dict = future.result()
                for phi_deg, pt in res_phi_dict.items():
                    results_by_phi[phi_deg][float(res_theta)] = pt
                    results_by_phi[phi_deg][float(res_theta + np.pi)] = pt
                print(f"[Progress: {completed}/{total_jobs} unique angles finalized]", flush=True)
            except Exception as exc:
                print(f"Worker generated an exception: {exc}", flush=True)

    for phi_deg in phi_deg_vals:
        phi_label = f"{int(phi_deg)}" if float(phi_deg).is_integer() else f"{phi_deg}"
        export = {
            "metadata": {
                "run_name": run_name_0,
                "variant": assigned_variant,
                "t_perp": float(ACTIVE_PARAMS["t_Ta_inter"]),
                "V_CoTa": float(ACTIVE_PARAMS["V_CoTa"]),
                "mu_Co": float(ACTIVE_PARAMS["mu_Co"]),
                "J_Co": float(ACTIVE_PARAMS["J_Co"]),
                "J_CoTa": float(ACTIVE_PARAMS["J_CoTa"]),
                "ta_layers": str(ACTIVE_PARAMS.get("ta_layers", "AB")),
                "overrides": ABLATION_OVERRIDES[assigned_variant],
                "active_params": ACTIVE_PARAMS,
                "phase": cfg_type,
                "L": L,
                "eta_0": eta_0,
                "h_tesla": assigned_h,
                "chi": assigned_chi,
                "phi_deg": float(phi_deg),
                "clockwise_sample_rotation": clockwise_sample_rotation,
                "electronic_zeeman": False,
                "rashba_soc": 0.0,
                "half_period_mirrored": True,
                "temperature_K": 0.0,
            },
            "results": []
        }

        for theta in sorted(results_by_phi[phi_deg].keys()):
            row = {"theta_rad": float(theta), "theta_deg": float(theta * 180.0 / np.pi)}
            row.update(results_by_phi[phi_deg][theta])
            export["results"].append(row)

        jp = out_dir / (
            f"results_Job8_{assigned_variant}_h{assigned_h}_chi{chi_label}_phi{phi_label}.json"
        )
        with open(jp, "w") as f:
            json.dump(export, f, indent=2)
        print(f"Saved {out_dir.name}/{jp.name}", flush=True)

    print(f"\nJob 8 Task {task_id}/{len(ALL_TASKS)} ({assigned_variant}, h={assigned_h}T, chi={chi_label}) complete!", flush=True)
