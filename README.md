# COxTAS2: a unified real-space model for ARPES and zero-field AMR in Co$_{1/3}$TaS$_2$

Exact-diagonalization tight-binding + classical-Kondo model of intercalated Co$_{1/3}$TaS$_2$.
One real-space Hamiltonian (two 2H-TaS$_2$ layers plus a √3×√3 Co superlattice on a 30×30
periodic supercell, 4200 spin-resolved states) is used to compute **both**

* **ARPES**: unfolded spectral function $A(\mathbf k,E)$ and vector spin-ARPES, at the Fermi
  level (2D Fermi surface) and along the three superlattice $K_\text{Co}$–$M_\text{Co}$–$K'_\text{Co}$ cuts;
* **transport**: Kubo–Greenwood conductivity tensor, the zero-field anisotropic
  magnetoresistance (zfAMR) $\rho_{xx}(\theta,\phi)$, the Hall response and current-induced spin response.

*Snapshot: 2026-12-06. This README documents the code as committed and the provenance of every
results folder. Detailed physics notes and the working plan live in the Claude project
"Co3rdTa2S" (`co1_3tas2_project_master_documentation.md`, `claude/co1_3tas2_story_and_reorganization_plan.md`).*

---

## 1. The physical picture in one paragraph

A single chiral, $C_3$-broken triple-Q (3Q) Co spin texture drives **two electronic channels**.

* **Co channel** ($t_\text{Co}$, $\mu_\text{Co}$, $J_\text{Co}$): the narrow Co γ band. The 3Q exchange
  $J_\text{Co}$ gaps it at the three $M_\text{Co}$ points, producing the γ pockets and the **double van Hove
  singularity on 3/3 cuts** seen in ARPES. A 1Q stripe gives it on 2/3 cuts; 120° order on none.
* **Ta channel** (Ta bilayer + Ising SOC + $t_\perp$ + $J_\text{CoTa}$): every Ta site neighbours exactly one Co,
  so $J_\text{CoTa}$ acts as a strong, tiled non-coplanar exchange field on the Ta electrons. Together with Ising
  SOC it produces the **zfAMR** (peak / ripple / current-direction hierarchy) after field-cooled canting.

ARPES features are essentially insensitive to $J_\text{CoTa}$ and $t_\perp$; the AMR is insensitive to $J_\text{Co}$.

## 2. Model

### 2.1 Lattice and Hilbert space
* $L=30$, $N_\text{cells}=900$; Ta layer A and layer B (1800 sites); Co on $(n_1-n_2)\bmod 3=0$ (300 sites).
* State ordering `[up: 0..2099, down: 2100..4199]`.
* $\mathbf a_1=(1,0)$, $\mathbf a_2=(1/2,\sqrt3/2)$; $\mathbf d_A=(0,0)$, $\mathbf d_B=(1/2,1/(2\sqrt3))$, $\mathbf d_\text{Co}=(0,1/\sqrt3)$.
* $L$ must be a multiple of 6 for the 3Q pattern to fit the periodic boundaries.

### 2.2 Hamiltonian terms (`BASE_PARAMS`, energies in eV)

| Term | Parameter | Value | Channel | Role |
|---|---|---|---|---|
| Ta NN hopping | `t_Ta_intra` $t_1$ | 0.700 | Ta | bandwidth |
| Ta 2nd / 3rd NN | `t2_Ta_intra`, `t3_Ta_intra` | 0.035, 0.105 | Ta | Fermi-surface geometry |
| Ta chemical potential | `mu_Ta` | 1.750 | Ta | filling |
| Ising SOC | `lambda_soc` λ | 0.200 | Ta | imaginary NN hopping, opposite sign on A/B (spin–valley locking) |
| Bilayer hopping | `t_Ta_inter` $t_\perp$ | **0.065 or 0.15** (see §2.4) | Ta | 3 A–B bonds; form factor 3 at Γ, 1 at M, 0 at K |
| Co hopping | `t_Co` | −0.0434 | Co | narrow γ band |
| Co chemical potential | `mu_Co` | 2.545·`t_Co` | Co | 3/4 filling (Martin–Batista nesting) |
| Co Kondo | `J_Co` | 0.028 | Co | **double vHs** |
| Co–Ta hybridization | `V_CoTa` | **0.07 or 0** (see §2.4) | coupling | Co ↔ 3 A + 3 B Ta neighbours |
| Co-moment → Ta exchange | `J_CoTa` | 0.280 (= 10·`J_Co`) | Ta | **AMR engine** |
| Lorentzian broadening | `eta`, `eta_0` | 0.015 | – | ARPES and Kubo |

### 2.3 Magnetic textures and field
* `broken_3Q` (flagship, 2-up/2-down): $\mathbf S_{i,0}=(p_1,p_2,p_3)/\sqrt3$ with $p_1=(-1)^x$, $p_2=(-1)^y$, $p_3=(-1)^{x+y}$.
  `symmetric_3Q` (1-up/3-down) is also implemented. Both are regular tetrahedra, $|\chi_\text{sc}|=4/(3\sqrt3)$.
* In-plane remnant canting (Jobs 1 and 2): $\mathbf S'_i=\mathbf S_{i,0}+\chi h_0(\mathbf S_{i,0}\cdot\hat h)\hat h$, normalized, with
  $h_0=h\,g\mu_B$ (`tes_to_ev = 1.1576e-4`). Clockwise sample rotation: $\theta_\text{eff}=-\theta$.
* Out-of-plane canting (Job 3): $S'_z=S_{0,z}+\chi h_z$, normalized.
* Bare electronic Zeeman: **off** in transport (zfAMR is measured at B = 0); **on** in the ARPES jobs.

### 2.4 Canonical parameter choice (decided and applied December 2026)
* **`V_CoTa = 0`** is the canonical model. It is not needed for the ARPES or AMR signatures and it distorts the
  Star-of-David Fermi surface. In the pre-switch results folders (§4) `full` means `V_CoTa = 0.07`,
  and the canonical point is their `no_V_CoTa` ablation.
* **$t_\perp$ = 0.065 eV** is the canonical *bare* Ta–Ta hopping. This is the pristine 2H-TaS$_2$ value
  (Luo et al., Nano Lett. 26, 1011 (2026)). The same paper measures 150 meV in Co$_{0.33}$TaS$_2$ at $k_z=0$
  around $M_0$, attributed to Co-mediated hopping, with the splitting vanishing at $k_z=\pi/c$. The plan is to include
  that measured value through a $k_z$-resolved transport average ($t_\perp^\text{eff}=t_\perp(0)\lvert\cos(k_zc/2)\rvert$),
  not as the bare hopping.
* **Applied in code (commits after tag `snapshot-2026-12-06`):** `job1/2/3`, `KMKtag_AND_ARPES_hightenedkondo.py`,
  `main.py` and `chi_sweep.py` use `t_Ta_inter = 0.065`, `V_CoTa = 0` and write to new `*_tperp0.065_V0` folders,
  so no earlier result is overwritten. In the ablation sets the key `full` is the canonical baseline and
  `no_V_CoTa` is replaced by `with_V_CoTa` (adds V = 0.07 back). The pre-switch code is at tag `snapshot-2026-12-06`;
  `main_good_results_pre9_11.py` and `KMKtag_…_withVcota.py` are historical and were not switched.
* The measured-value check is **Job 4** (`job4_tperp_scan.py`, §3.1).

### 2.5 Observables
* **Transport:** velocity operators are built together with $H$; Lorentzian-weighted Kubo at $E_F=0$ gives
  $\sigma_{xx},\sigma_{yy},\sigma_{xy}^\text{sym}$ and the Berry-curvature part $\sigma_{xy}^\text{anti}$. These are rotated to the
  current frame $\phi$ and inverted to give $\rho$. $S(\theta+\pi)=S(\theta)$ is exact, so 45 angles on $[0,180°)$ are
  mirrored to 90.
* **ARPES:** unfolded with photoelectron weights 1.0 (layer A), 0.1 (layer B) and 0.5 (Co). Outputs are a 2D map at $E_F$
  (300×300) and 1D cuts at 0°, 60° and 120°. $A$, $S_x$, $S_y$, $S_z$ are computed from $\psi_{n\uparrow},\psi_{n\downarrow}$.

## 3. Code map

### 3.1 Compute scripts (cluster, SLURM)

| Script | What it computes | Key settings as committed | Output (on cluster) | SLURM | Plotter |
|---|---|---|---|---|---|
| `job1_ablation_spin.py` | **Job 1**: T=0 zfAMR + spin response; 14 tasks = `full` (canonical) at h ∈ {11, 40} T × χ ∈ {1, 10, 100} plus 8 ablations at h=40, χ=100 (no_SOC, no_t2_t3, no_t_inter, **with_V_CoTa**, no_J_Co, no_Co_block, weak_J_CoTa, no_J_CoTa); φ = 0…90° in 15° steps | **t⊥=0.065, V=0**, Zeeman off, Rashba 0, broken_3Q | `job1_ablation_spin_results_tperp0.065_V0/Job1_<variant>_broken_3Q_eta0.015_h<h>_chi<chi>/results_*_phi<phi>.json` + `parameters.txt` | `job1_ablation_spin.sbatch` (14 × 17 CPUs, 60 GB) | `plot_job1.py` |
| `job2_ARPES_finite_h.py` | **Job 2**: vector spin-ARPES for the 9 variants (as Job 1) at h0_ref, 40 T/θ=0° (trough), 42° (ripple R2), 130° (main peak); χ=100 | **t⊥=0.065, V=0**, in-plane Zeeman on | `job2_ARPES_ablation_results_tperp0.065_V0/Job2_<variant>/*.npz` | `job2_ARPES_finite_h.sbatch` (9 × 5 CPUs, 32 GB) | `plot_job2_ARPES.py` |
| `job3_ARPES_finite_hz.py` | **Job 3**: vector spin-ARPES for the 9 variants at $h_z$ = 0, +11, +40, −40 T; χ=100 | **t⊥=0.065, V=0**, $\sigma_z$ Zeeman on | `job3_ARPES_finite_hz_results_tperp0.065_V0/Job3_<variant>/*.npz` | `job3_ARPES_finite_hz.sbatch` (9 × 5 CPUs, 32 GB) | `plot_job3_ARPES_hz.py` |
| `job4_tperp_scan.py` | **Job 4**: t⊥ scan of the canonical model at h=40 T, χ=100. 11 values = the 5 Gauss–Legendre $k_z$ nodes for t⊥(k_z=0)=0.15 (0.0110, 0.0532, 0.1061, 0.1403, 0.1496) + {0, 0.03, 0.065, 0.08, 0.12, 0.15}. Generated from Job 1 (same Hamiltonian, solver and JSON schema) plus per-θ band filling `n_Ta_per_site`, `n_Co_per_site` | V=0, Zeeman off | `job4_tperp_scan_results_V0/Job4_tperp<value>_broken_3Q_eta0.015_h40.0_chi100/results_Job4_*_phi<phi>.json` | `job4_tperp_scan.sbatch` (11 × 17 CPUs, 60 GB) | `plot_job4_tperp_scan.py` |
| `KMKtag_AND_ARPES_hightenedkondo.py` | Zero-field ARPES for 3Q (tetrahedral), 1Q (stripe) and 120° textures: dashboards + `Summary_DoubleVHS_3Q_1Q_2Q_*.pdf` | **t⊥=0.065, V=0** (before the switch, output dir, V and t⊥ were edited by hand between runs; §4) | `JointModel_Coupled_NNNN_K0MK0tag_Superlattice_rotated_tperp0.065_V0/` | – | built in |
| `KMKtag_AND_ARPES_hightenedkondo_withVcota.py` | Older version of the above (3Q vs 1Q only) | t⊥=0.065, V=0.07 | `JointModel_…_Superlattice_rotated/` | – | built in |
| `main.py` | T=0 canted-3Q zfAMR + Hall (AHE/PHE split), 72 tasks: h ∈ {11, 30, 40, 50} × χ ∈ {1, 10, 100} × 6 θ-chunks; φ = 0…90° | **t⊥=0.065, V=0**, $J_\text{CoTa}$=10 $J_\text{Co}$, broken_3Q, `p_sat=None` (no saturation) | `zfAMR_results_tperp0.065_V0/no_sat_Under90_JointModel_Transport_T0_Canted_broken_3Q_eta0.015_h<h>/` (relative to cwd). Pre-switch runs: `zfAMR_FC_results/theta_correct_no_sat_under90/` | (sbatch not in repo) | `plot_zfAMR.py`, `plot_peaks.py` |
| `main_good_results_pre9_11.py` | Earlier version of `main.py`, kept as the provenance anchor of the original zfAMR results; runs broken_3Q **and** symmetric_3Q; φ ∈ {0, 90, 120, 180, 240, 270} | t⊥=0.065, V=0.07 | `JointModel_Transport_T0_Canted_<cfg>_eta0.015_h<h>/` | – | `plot_zfAMR.py` (older folder pattern) |
| `chi_sweep.py` | Phase 2A dense χ sweep: 17 χ values from 1 to 175; tasks 1–17 broken_3Q, 18–34 symmetric_3Q; also writes DOS, net spin, chirality and canting diagnostics | **t⊥=0.065, V=0** | `chi_sweep_results_tperp0.065_V0/no_sat_Under90_…_h<h>/` | (sbatch not in repo) | `plot_chi_sweep.py`, `plot_peaks.py` |
| `SpinDynamics_MC.py` | Phase 2 detour: classical Metropolis MC on the Co lattice (6-term model: $J_1,J_2,D,B_\text{bq},K,\mathbf H$) for FC/ZFC/hysteresis | 5000 sweeps | `Spin_phase_diagram_MC_5000sweeps___newLogic_mstag0_4/` | – | – |

### 3.2 Plotting and analysis

| Script | Reads | Produces |
|---|---|---|
| `plot_job1.py` | `job1_ablation_spin_results_tperp0.065_V0/` | `plots/spin_vs_AMR/`, `plots/ablation_summary/` (AMR grid, Hall grid, scorecard, `ablation_summary_table.csv`). AMR$_{xx}$ = (ρ − ⟨ρ⟩)/⟨ρ⟩ |
| `plot_job2_ARPES.py` | `job2_ARPES_ablation_results_tperp0.065_V0/` | `plots/2D_vector_spin/`, `plots/1D_vector_spin/`, `plots/ablation_summaries/` (incl. `Bridge_FullModel_ARPES_to_AMR.pdf`). Peaks above 6 GB of memory; its sbatch requests 32 GB |
| `plot_job3_ARPES_hz.py` | `job3_ARPES_finite_hz_results_tperp0.065_V0/` | the same layout, plus `Bridge_FullModel_hz_Evolution.pdf` and `Bridge_withVcota_hz_Evolution.pdf` |
| `plot_job4_tperp_scan.py` | `job4_tperp_scan_results_V0/` (or a CLI path) | `plots/Job4_AMR_vs_tperp.pdf`; `Job4_Diagnostics_vs_tperp.pdf` (peak-to-peak, main-peak angle, shape correlation with t⊥=0.065, ⟨ρ⟩, DOS$_\text{Ta/Co}(E_F)$, filling); `Job4_kz_average.pdf` (σ averaged over the Gauss–Legendre nodes, then inverted); `job4_tperp_summary.csv` |
| `plot_zfAMR.py` | `no_sat_Under90_…` folders under `/home/amsalda/Co3rd_Ta_S2/zfAMR_results_tperp0.065_V0/` | per-χ/φ zfAMR overlays. Applies `THETA_OFFSET_DEG = -90` (simulation 148° ↔ experiment 58°) |
| `plot_peaks.py` | `zfAMR_results_tperp0.065_V0/` if present, else `zfAMR_FC_results/theta_correct_no_sat_under90/` (or a CLI path, e.g. a χ-sweep folder) | Phase 1: peak tracking vs φ, tensor decomposition, Fourier harmonics, cross-χ summaries |
| `plot_chi_sweep.py` | `chi_sweep_results_tperp0.065_V0/` | Phase 2A: 4-peak position/amplitude vs χ, harmonics, heatmap, DOS/spin diagnostics |
| `plot_zfAMR_finite_T.py` | older finite-T (MC-coupled) zfAMR JSONs | legacy, August 2026 |

### 3.3 `legacy tests/`
Early exploration: uncoupled/tunnelling/Kondo ARPES prototypes, single-layer TaS$_2$ ARPES, triangular
Kondo-lattice tests, $K$–$M$–$K'$ prototypes (incl. a Rashba + strain variant), and the first Kubo AHE test
(`Co3rd_TaS2_HEwithKubo.py`). Not used by the current pipeline.

## 4. Results folders: provenance

Results are not tracked in git (see `.gitignore`). The table lists every folder in the local mirror.
`t⊥`/`V` come from `parameters.txt`, JSON metadata or dashboard `.txt` files where available; ★ marks a value inferred from the folder name.

| Folder | Produced by | t⊥ | V_CoTa | Notes |
|---|---|---|---|---|
| `job1_ablation_spin_results/` | Job 1 (earlier BASE) | 0.065 | 0.07 | its `Job1_no_V_CoTa_*` subfolder = **canonical point** (h=40, χ=100) |
| `job1_ablation_spin_results_correct_t_inter/` | Job 1 (pre-switch code, tag `snapshot-2026-12-06`) | 0.15 | 0.07 | |
| `job2_ARPES_ablation_results/` | Job 2 (earlier BASE) | 0.065 | 0.07 | its `Job2_no_V_CoTa` = canonical point |
| `job2_ARPES_ablation_results_correct_t_inter/` | Job 2 (pre-switch code, tag `snapshot-2026-12-06`) | 0.15 | 0.07 | file `2D_VecSpin_no_V_CoTa_h_inplane.pdf` was renamed by hand |
| `job3_ARPES_finite_hz_results/` | Job 3 (pre-switch code, tag `snapshot-2026-12-06`) | 0.15 | 0.07 | `hz0_ref` identical to Job 2 (0.15) `h0_ref` |
| `JointModel_…_Superlattice_rotated/` `*_20261112_*` | `KMKtag_…_withVcota.py` | 0.065 ★ | 0.07 | 3Q vs 1Q |
| `JointModel_…_Superlattice_rotated/` `*_noVcota_20261130_213012` | `KMKtag_…` (3Q/1Q/120° version, hand-edited) | 0.065 ★ | **0** | **canonical** zero-field ARPES summary |
| `JointModel_…_rotated_t_inter0_15/` | `KMKtag_…` (hand-edited) | 0.15 ★ | 0 | |
| `JointModel_…_rotated_t_inter0_15_yesVcota/` | `KMKtag_…` (pre-switch code, tag `snapshot-2026-12-06`) | 0.15 | 0.07 | |
| `zfAMR_FC_results/theta_correct_no_sat_under90/` | `main.py` + `plot_zfAMR.py`/`plot_peaks.py` | 0.065 | 0.07 | headline zfAMR overlay, φ-tracking, harmonics (h = 11, 40 T) |
| `chi_sweep_results/` | `chi_sweep.py` + plotters | 0.065 | 0.07 | only broken_3Q is in the local mirror |
| `___paper_results/` | copies for the ARPES manuscript | mixed | 0 | the two `no_V_CoTa` plots are t⊥=0.065 (canonical); `Summary_DoubleVHS_…_20261201_003642` is the t⊥=0.15 version |
| `*_tperp0.065_V0/` (Job 1/2/3, KMKtag, zfAMR, χ sweep) | canonical code (after the switch) | 0.065 | 0 | **to be produced** |
| `job4_tperp_scan_results_V0/` | Job 4 | scanned | 0 | **to be produced** |

## 5. Running on the cluster

* Workspace `/home/amsalda/Co3rd_Ta_S2/`. Environment: `module load anaconda; source activate my_env`.
  SLURM partition `cpu`, QoS `ymeir`, constraint `cpu256`. **Group limit: 300 CPUs.**
* Submit with `sbatch job1_ablation_spin.sbatch` etc. Logs go to `/home/amsalda/Co3rd_Ta_S2/jobs/`. Plot with the matching `plot_*.sbatch`.
* Every script sets `OPENBLAS/OMP/MKL_NUM_THREADS=1` **before** importing numpy (workers run in a `ProcessPoolExecutor`).
  Keep this when adding scripts.
* Memory (measured at L = 30): one Job 1/Job 4 worker peaks at 2.4 GB, so 15 workers ≈ 36 GB of the 60 GB requested;
  one Job 2/3 worker peaks at 0.9 GB (4 workers ≈ 4 GB of 32 GB). The ARPES plotters peak above 6 GB and request 32 GB;
  `plot_job1` and `plot_job4` request 20 GB. The group limit is 60 GB per job.
* **`submit_pipeline.sh`** submits Jobs 1 → 2 → 3 → 4 chained with SLURM dependencies, each followed by its plotter.
  Each job starts when the previous one has ended, which keeps the group under 300 CPUs (Job 1 + Job 4 would be 425).
  `bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh` runs everything; `... submit_pipeline.sh 1 4` runs a subset;
  `DRYRUN=1 bash ...` previews; `NOPLOT=1` skips the plotters; `DEP=afterok` stops the chain if a task fails.
* Output paths are **hardcoded absolute cluster paths** (`/home/amsalda/Co3rd_Ta_S2/...`). `main.py` and `chi_sweep.py`
  write relative to the working directory.

## 6. Data formats

* **Job 1 / main / chi_sweep JSON:** `{"metadata": {...active_params, h_tesla, chi, phi_deg, eta_0, electronic_zeeman...}, "results": [per-θ dicts]}`.
  Per-θ keys include `sigma_xx/yy/xy/yx`, `sigma_xy_sym/anti`, `rho_xx/yy/xy/yx`, `rho_xy_sym/anti`, `dos_EF`, `dos_Ta_EF`, `dos_Co_EF`,
  net/RMS electron and Co spins, `sc_parpar_S*`, `sc_perppar_S*` (spin-current), and `edel_bulk_S*` / `edel_layA_S*` (Edelstein).
  σ is stored in the current frame of each φ file. ρ = σ⁻¹ reproduces the stored `rho_xx` to machine precision.
* **Job 2 / 3 `.npz`:** `A_2D`, `Sx_2D`, `Sy_2D`, `Sz_2D`, `kx_2D`, `ky_2D` (300×300 at $E_F$); `A_1D`, `Sx_1D`, `Sy_1D`, `Sz_1D`
  (3 cuts × E × k), `E_grid`; scalars `co_net_Sz`, `scalar_chirality`, `max_abs_P*`.

## 7. Experimental reference data

The zfAMR measurements belong to the experimental collaborators and are **not stored in this repository**.
Model curves are compared with their field-written zfAMR figure: Fig. 3, devices A and B, 4 K after an in-plane
preparation field, with the transport axis at about 5° and 84° from a crystal edge. ARPES comparisons are made at the
Fermi level and along the superlattice $K_\text{Co}$–$M_\text{Co}$–$K'_\text{Co}$ cuts.

## 8. Known issues and open checks

* Canonical switch is applied in code; the canonical Job 1/2/3 runs (and, if wanted, `main.py`, `chi_sweep.py`, KMKtag)
  still have to be run on the cluster.
* $t_\perp$ treatment: implemented as Job 4 (scan + 5-point Gauss–Legendre $k_z$ average with $t_\perp(0)$ = 0.15); results pending.
* `THETA_OFFSET_DEG = -90` in `plot_zfAMR.py`/`plot_peaks.py` aligns simulation and experiment. It needs a geometric
  justification (crystal-axis convention) or must be declared as a fitted offset.
* Symmetry check: by $\mathcal U=T_{3\mathbf a_2}R_z(\pi)$, uniform in-plane spin-ARPES must vanish at $h=0$ and for all $h_z$.
  Verify on raw `Sx_2D`, `Sy_2D` (the normalized max-P metric in the summary CSVs is not conclusive).
* The ablation scorecard reports mean $|\rho_{xy}|$, which scales with $\rho_{xx}^2$. Compare $\sigma_{xy}^\text{anti}$ instead.
* Ablations are run at fixed chemical potentials, so they change the band filling. $n_\text{Ta}$ and $n_\text{Co}$ per variant are not yet recorded.
* Job 2 has the Zeeman term on and Job 1 has it off, so the ARPES↔AMR bridge compares slightly different Hamiltonians.
* `J_CoTa = 10·J_Co` was chosen to resolve the chiral gap at η = 15 meV; only 1× and 10× have been tested.
* The Ising-SOC slope at M is about 2.65 eV·Å (Luo et al. fit 0.6 eV·Å); the per-layer spin splitting at K is about 2.1 eV.
* Duplicated Hamiltonian builders across scripts. Consolidating them into one module (with a regression test) is planned.

## 9. History

Earlier commits (June–July 2026) contain the legacy scripts and the first `main.py`, `chi_sweep.py` and `SpinDynamics_MC.py`.
The snapshot commits of 2026-12-06 add every script and SLURM file that produced the current results, unchanged,
plus this README and `.gitignore`. They are tagged `snapshot-2026-12-06`.
The canonical switch (V_CoTa = 0, bare t⊥ = 0.065) and Job 4 (t⊥ scan) were added in the commits that follow that tag.
