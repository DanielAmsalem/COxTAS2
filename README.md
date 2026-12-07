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
| Bilayer hopping | `t_Ta_inter` $t_\perp$ | **0.065** (`canonical_params.py`; 0.15 in some earlier runs, §4) | Ta | 3 A–B bonds; form factor 3 at Γ, 1 at M, 0 at K |
| Co hopping | `t_Co` | **−0.062** (`canonical_params.py`; Luo et al. 2026, Eq. 1; −0.0434 = 0.7 × that before 2026-12-07) | Co | narrow γ band |
| Co chemical potential | `mu_Co` | **−0.14309** at V = 0.07 (`canonical_params.py`; bare level re-tuned so the γ band keeps the 3Q filling of the paper's μ = 2.545 t, §2.4) | Co | γ-pocket size; near "3/4 filling" of the γ band (Martin–Batista nesting) |
| Co Kondo | `J_Co` | **0.040** (`canonical_params.py`; 0.028 before 2026-12-07) | Co | **double vHs** |
| Co–Ta hybridization | `V_CoTa` | **`canonical_params.py`** (0.07 provisional; chosen by Job 5) | coupling | Co ↔ 3 A + 3 B Ta neighbours |
| Co-moment → Ta exchange | `J_CoTa` | 0.280 (`J_COTA`, fixed; = 10 × the old 0.028) | Ta | **AMR engine** |
| Lorentzian broadening | `eta`, `eta_0` | 0.015 | – | ARPES and Kubo |

### 2.3 Magnetic textures and field
* `broken_3Q` (flagship, 2-up/2-down): $\mathbf S_{i,0}=(p_1,p_2,p_3)/\sqrt3$ with $p_1=(-1)^x$, $p_2=(-1)^y$, $p_3=(-1)^{x+y}$.
  `symmetric_3Q` (1-up/3-down) is also implemented. Both are regular tetrahedra, $|\chi_\text{sc}|=4/(3\sqrt3)$.
* In-plane remnant canting (Jobs 1 and 2): $\mathbf S'_i=\mathbf S_{i,0}+\chi h_0(\mathbf S_{i,0}\cdot\hat h)\hat h$, normalized, with
  $h_0=h\,g\mu_B$ (`tes_to_ev = 1.1576e-4`). Clockwise sample rotation: $\theta_\text{eff}=-\theta$.
* Out-of-plane canting (Job 3): $S'_z=S_{0,z}+\chi h_z$, normalized.
* Bare electronic Zeeman: **off** in transport (zfAMR is measured at B = 0); **on** in the ARPES jobs.

### 2.4 Canonical parameter choice (December 2026)
* **Single source:** `canonical_params.py` holds `T_PERP`, `V_COTA`, the Co parameters `T_CO`, `J_CO`, `MU_CO`
  (`MU_CO_PAPER` for reference) and `J_COTA`. Jobs 1–6, the zero-field ARPES script, `main.py`, `chi_sweep.py` and their
  plotters import it, and every output folder carries the values (`TAG`, e.g. `*_tperp0.065_V0.07_tCo0.062_muCo0.1431`),
  so runs with different values never mix. Folders named `*_tperp0.065_V0.07` without the Co suffix used the old,
  0.7-scaled Co parameters.
* **$t_\perp$ = 0.065 eV** is the canonical *bare* Ta–Ta hopping: the pristine 2H-TaS$_2$ value
  (Luo et al., Nano Lett. 26, 1011 (2026)). Their 150 meV in Co$_{0.33}$TaS$_2$ is a $k_z=0$, Co-dressed value
  (the splitting vanishes at $k_z=\pi/c$); it is tested with the $k_z$-resolved scan of **Job 4**, not used as the bare hopping.
* **`V_CoTa` ≠ 0.** `V_CoTa = 0` keeps the circles inside the Star-of-David triangles in ARPES but ruins the zfAMR
  compared with experiment; `V_CoTa = 0.07` eV (0.1 $t_1$) reproduces it. The exact value is chosen with **Job 5**
  (V_CoTa scan of ARPES and AMR). Until then `V_COTA_DEFAULT = 0.07` in `canonical_params.py` is provisional: set
  the chosen value there, or submit with `V_COTA=<value>` for a one-off run.
* **Dressed Co level (Job 5 analysis, 2026-12-07).** V_CoTa does two separate things. (i) It couples the Co and Ta
  channels; this is what the zfAMR needs. (ii) By level repulsion from the mostly filled Ta band it pushes the Co level
  up by κV², κ ≈ 2.4 eV⁻¹ at the band centre (≈ 3 eV⁻¹ at the band bottom). The γ pockets are shallow (band bottom
  10–25 meV below $E_F$), so V = 0.07 (a ~15 meV shift) cuts the Co filling at h = 0 from 0.34 to 0.13 per Co site and
  removes the circles in the Star-of-David triangles. That is the whole ARPES "cost" of V. Re-tuning `mu_Co` from
  −0.1105 to −0.0957 eV at V = 0.07 restores the V = 0 filling and Fermi surface, and the zfAMR stays that of
  V = 0.07 (shape correlation 0.996 at φ = 0 and 0.96 at φ = 90°; peak-to-peak 96 % vs 110 % at φ = 0; checked
  off-cluster at L = 30, 23 angles). ARPES therefore fixes the *dressed* level $\tilde\varepsilon_\text{Co}=-\mu_\text{Co}+\kappa V^2$,
  not V; the zfAMR fixes V. **Job 6** scans V at fixed dressed level (`co_level.py` re-tunes `mu_Co` per task).
  (These numbers used the old 0.7-scaled Co parameters; see the next bullet.)
* **Co parameters from experiment (2026-12-07 evening).** `t_Co`, `J_Co` and the reference μ come from the Co-only 3Q fit
  of H.-L. Luo et al., Nat. Commun. 17, 3610 (2026), Eq. (1): t = −0.062 eV, J = 0.04 eV, μ = 2.545 t (μ = 2t, J = 0
  without 3Q). Earlier code used these numbers × t₁ = 0.7; the literal values are now canonical, because with them the
  paper's model reproduces the measured γ_K band bottom (−34.5 meV vs ≈ −35 meV, their Fig. 2e). `J_CoTa` stays 0.28 eV.
  The paper's μ is the level of a Co-only model, i.e. already dressed. In the joint model the bare `mu_Co` is re-tuned
  per V so the γ band keeps that model's 3Q filling (0.34 e per Co at h = 0; the paper calls it "slightly away from
  3/4-filling", where 3/4 filling means the γ band filled up to its M-point vHs, 0.5 e per Co for this sign of t).
  At V = 0.07 this gives `MU_CO` = −0.14309 eV = 2.308 t_Co (L = 30, off-cluster), with γ_K = −32.5 meV and
  γ_M = −6.5 meV (measured ≈ −35 and ≈ −23 meV; the paper's own model also places γ_M too high, their Supplementary
  Fig. S16). μ = 2t_Co (−0.124 eV) instead gives γ_K = −51.5, γ_M = −25.5 meV and 0.53 e per Co (≈ the exact 3/4 γ-band filling, 0.5).
  zfAMR check with these parameters (V = 0.07, MU_CO; off-cluster, L = 30, h = 40 T, χ = 100, 23 angles): shape correlation with the old V = 0.07 reference 0.97 at φ = 0 and 0.87 at φ = 90° (0.79 and 0.43 with V = 0); peak-to-peak 118 % / 66 % vs 110 % / 49 %. At φ = 90° the main peak grows and moves by ~8° and the small ripple near 135° (experimental frame) turns into a dip; whether that matches experiment better or worse needs the experimental curves. Job 6 maps how it depends on V.
* **"3/4 filling" in this repository** means the γ-band filling above. The total filling of the joint model
  (`Functions/get_filling_factor.py`, ν = occupied / all states) is a different quantity: μ_Ta = 2.5 t₁ was chosen to make
  it 3/4, which no measurement requires (ν = 0.767 at the canonical point). μ_Ta's experimental check is the Ta bands:
  α/β band bottoms at M ≈ −0.52/−0.31 eV for x ≈ 0.29–0.33 (Luo et al., Fig. 2e); open, see §8.
* History: the commits right after tag `snapshot-2026-12-06` briefly made `V_CoTa = 0` canonical (folders
  `*_tperp0.065_V0`, variant `with_V_CoTa`); this was reverted the same day. `no_V_CoTa` is again the ablation that
  switches V off. `main_good_results_pre9_11.py` and `KMKtag_…_withVcota.py` are historical and untouched.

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
| `job1_ablation_spin.py` | **Job 1**: T=0 zfAMR + spin response; 14 tasks = `full` (canonical) at h ∈ {11, 40} T × χ ∈ {1, 10, 100} plus 8 ablations at h=40, χ=100 (no_SOC, no_t2_t3, no_t_inter, no_V_CoTa, no_J_Co, no_Co_block, weak_J_CoTa, no_J_CoTa); φ = 0…90° in 15° steps | **t⊥, V_CoTa from `canonical_params.py`**, Zeeman off, Rashba 0, broken_3Q | `job1_ablation_spin_results_<TAG>/Job1_<variant>_broken_3Q_eta0.015_h<h>_chi<chi>/results_*_phi<phi>.json` + `parameters.txt` | `job1_ablation_spin.sbatch` (14 × 17 CPUs, 60 GB) | `plot_job1.py` |
| `job2_ARPES_finite_h.py` | **Job 2**: vector spin-ARPES for the 9 variants (as Job 1) at h0_ref, 40 T/θ=0° (trough), 42° (ripple R2), 130° (main peak); χ=100 | canonical t⊥, V_CoTa; in-plane Zeeman on | `job2_ARPES_ablation_results_<TAG>/Job2_<variant>/*.npz` | `job2_ARPES_finite_h.sbatch` (9 × 5 CPUs, 32 GB) | `plot_job2_ARPES.py` |
| `job3_ARPES_finite_hz.py` | **Job 3**: vector spin-ARPES for the 9 variants at $h_z$ = 0, +11, +40, −40 T; χ=100 | canonical t⊥, V_CoTa; $\sigma_z$ Zeeman on | `job3_ARPES_finite_hz_results_<TAG>/Job3_<variant>/*.npz` | `job3_ARPES_finite_hz.sbatch` (9 × 5 CPUs, 32 GB) | `plot_job3_ARPES_hz.py` |
| `job4_tperp_scan.py` | **Job 4**: t⊥ scan at the canonical V_CoTa, h=40 T, χ=100. 11 values = the 5 Gauss–Legendre $k_z$ nodes for t⊥(k_z=0)=0.15 (0.0110, 0.0532, 0.1061, 0.1403, 0.1496) + {0, 0.03, 0.065, 0.08, 0.12, 0.15}. Generated from Job 1 (same Hamiltonian, solver and JSON schema) plus per-θ band filling `n_Ta_per_site`, `n_Co_per_site` | canonical V_CoTa, Zeeman off | `job4_tperp_scan_results_V<V_CoTa>_<CO_TAG>/Job4_tperp<value>_broken_3Q_eta0.015_h40.0_chi100/results_Job4_*_phi<phi>.json` | `job4_tperp_scan.sbatch` (11 × 17 CPUs, 60 GB) | `plot_job4_tperp_scan.py` |
| `job5_Vscan_AMR.py` | **Job 5 (AMR)**: V_CoTa scan at canonical t⊥, h=40 T, χ=100; 8 values V/t₁ = 0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20 (0–0.14 eV). Generated from Job 4 (same solver, schema and filling diagnostics) | t⊥ = 0.065, Zeeman off | `job5_Vscan_AMR_results_tperp0.065_<CO_TAG>/Job5_V<value>_broken_3Q_eta0.015_h40.0_chi100/results_Job5_*_phi<phi>.json` (fixed `MU_CO`; `MU_CO=-0.124` for the μ = 2t_Co variant) | `job5_Vscan_AMR.sbatch` (8 × 17 CPUs, 60 GB) | `plot_job5_Vscan.py` |
| `job6_dressedCo_AMR.py` | **Job 6 (AMR)**: V_CoTa scan at a fixed dressed Co level. Per task, `co_level.py` re-tunes `mu_Co` so the Co filling at h = 0 equals its V = 0 value (bracketed bisection on h = 0 diagonalizations), then runs Job 5's AMR. 6 values V/t₁ = 0, 0.05, 0.075, 0.10, 0.125, 0.15 (0–0.105 eV). Generated from Job 5 by `make_job6.py` (not in the repo); the calibrated parameters are passed to the workers explicitly | t⊥ = 0.065, Zeeman off | `job6_dressedCo_AMR_results_tperp0.065_tCo0.062/Job6_V<value>_broken_3Q_eta0.015_h40.0_chi100/results_Job6_*_phi<phi>.json` (+ `co_level_calibration.json`; `metadata.mu_Co`) | `job6_dressedCo_AMR.sbatch` (6 × 17 CPUs, 60 GB, 8 h) | `plot_job5_Vscan.py --job 6` |
| `job6_dressedCo_ARPES.py` | **Job 6 (ARPES)**: the same 6 values and the same calibration; Job 2 snapshots; the npz files also store `mu_Co` and the Co-only map `A_2D_Co` (γ pockets) | t⊥ = 0.065; Zeeman on for h ≠ 0 | `job6_dressedCo_ARPES_results_tperp0.065_tCo0.062/Job6_V<value>/ARPES_V<value>_<snapshot>.npz` (+ `co_level_calibration.json`) | `job6_dressedCo_ARPES.sbatch` (6 × 5 CPUs, 32 GB, 3 h) | `plot_job5_Vscan.py --job 6` |
| `co_level.py` | helper for Job 6: `calibrate_mu_co` (re-tune `mu_Co` to a target Co filling) and `co_filling` | – | – | – | – |
| `job5_Vscan_ARPES.py` | **Job 5 (ARPES)**: the same 8 V_CoTa values; Job 2 snapshots (h = 0 for comparison with ARPES at $E_F$, plus 40 T at 0/42/130°). Generated from Job 2; the npz files also store `V_CoTa`, `t_Ta_inter` | t⊥ = 0.065; Zeeman on for h ≠ 0 | `job5_Vscan_ARPES_results_tperp0.065_<CO_TAG>/Job5_V<value>/ARPES_V<value>_<snapshot>.npz` | `job5_Vscan_ARPES.sbatch` (8 × 5 CPUs, 32 GB) | `plot_job5_Vscan.py` |
| `KMKtag_AND_ARPES_hightenedkondo.py` | Zero-field ARPES for 3Q (tetrahedral), 1Q (stripe) and 120° textures: dashboards + `Summary_DoubleVHS_3Q_1Q_2Q_*.pdf` | canonical t⊥, V_CoTa (before the switch, output dir, V and t⊥ were edited by hand between runs; §4) | `JointModel_Coupled_NNNN_K0MK0tag_Superlattice_rotated_<TAG>/` | – | built in |
| `KMKtag_AND_ARPES_hightenedkondo_withVcota.py` | Older version of the above (3Q vs 1Q only) | t⊥=0.065, V=0.07 | `JointModel_…_Superlattice_rotated/` | – | built in |
| `main.py` | T=0 canted-3Q zfAMR + Hall (AHE/PHE split), 72 tasks: h ∈ {11, 30, 40, 50} × χ ∈ {1, 10, 100} × 6 θ-chunks; φ = 0…90° | canonical t⊥, V_CoTa; $J_\text{CoTa}$=10 $J_\text{Co}$, broken_3Q, `p_sat=None` (no saturation) | `zfAMR_results_<TAG>/no_sat_Under90_JointModel_Transport_T0_Canted_broken_3Q_eta0.015_h<h>/` (relative to cwd). Pre-switch runs: `zfAMR_FC_results/theta_correct_no_sat_under90/` | (sbatch not in repo) | `plot_zfAMR.py`, `plot_peaks.py` |
| `main_good_results_pre9_11.py` | Earlier version of `main.py`, kept as the provenance anchor of the original zfAMR results; runs broken_3Q **and** symmetric_3Q; φ ∈ {0, 90, 120, 180, 240, 270} | t⊥=0.065, V=0.07 | `JointModel_Transport_T0_Canted_<cfg>_eta0.015_h<h>/` | – | `plot_zfAMR.py` (older folder pattern) |
| `chi_sweep.py` | Phase 2A dense χ sweep: 17 χ values from 1 to 175; tasks 1–17 broken_3Q, 18–34 symmetric_3Q; also writes DOS, net spin, chirality and canting diagnostics | canonical t⊥, V_CoTa | `chi_sweep_results_<TAG>/no_sat_Under90_…_h<h>/` | (sbatch not in repo) | `plot_chi_sweep.py`, `plot_peaks.py` |
| `SpinDynamics_MC.py` | Phase 2 detour: classical Metropolis MC on the Co lattice (6-term model: $J_1,J_2,D,B_\text{bq},K,\mathbf H$) for FC/ZFC/hysteresis | 5000 sweeps | `Spin_phase_diagram_MC_5000sweeps___newLogic_mstag0_4/` | – | – |

Shared helpers: `canonical_params.py` (canonical `T_PERP`, `V_COTA`, folder `TAG`; env `V_COTA` overrides) and
`submit_pipeline.sh` (ordered submission with dependencies, §5).

### 3.2 Plotting and analysis

| Script | Reads | Produces |
|---|---|---|
| `plot_job1.py` | `job1_ablation_spin_results_<TAG>/` | `plots/spin_vs_AMR/`, `plots/ablation_summary/` (AMR grid, Hall grid, scorecard, `ablation_summary_table.csv`). AMR$_{xx}$ = (ρ − ⟨ρ⟩)/⟨ρ⟩ |
| `plot_job2_ARPES.py` | `job2_ARPES_ablation_results_<TAG>/` | `plots/2D_vector_spin/`, `plots/1D_vector_spin/`, `plots/ablation_summaries/` (incl. `Bridge_FullModel_ARPES_to_AMR.pdf`). Peaks above 6 GB of memory; its sbatch requests 32 GB |
| `plot_job3_ARPES_hz.py` | `job3_ARPES_finite_hz_results_<TAG>/` | the same layout, plus `Bridge_FullModel_hz_Evolution.pdf` and `Bridge_noVcota_hz_Evolution.pdf` |
| `plot_job4_tperp_scan.py` | `job4_tperp_scan_results_V<V_CoTa>_<CO_TAG>/` (or a CLI path) | `plots/Job4_AMR_vs_tperp.pdf`; `Job4_Diagnostics_vs_tperp.pdf` (peak-to-peak, main-peak angle, shape correlation with t⊥=0.065, ⟨ρ⟩, DOS$_\text{Ta/Co}(E_F)$, filling); `Job4_kz_average.pdf` (σ averaged over the Gauss–Legendre nodes, then inverted); `job4_tperp_summary.csv` |
| `plot_job5_Vscan.py` (`--job 5` default, `--job 6`) | `job5_Vscan_AMR_results_tperp0.065/` + `job5_Vscan_ARPES_results_tperp0.065/` (with the `_<CO_TAG>` suffix; Job 6: `job6_dressedCo_*_results_tperp0.065_tCo0.062/`) | `plots/JobN_decision_sheet.pdf` (one row per V_CoTa: A(k, E_F) at h=0, the 0/60/120° cuts, AMR at φ=0 and 90°); `JobN_ARPES_vs_V.pdf` (large ARPES panels, one colour scale per column: A(k, E_F), a zoom on one K_Co corner, the Co-only map for Job 6, the 0° cut); `JobN_AMR_vs_V.pdf`; `JobN_metrics_vs_V.pdf`; `jobN_Vscan_summary.csv` (Job 6 adds `mu_Co` from both runs and warns if they differ). Sbatch: `plot_job5_Vscan.sbatch`, `plot_job6_Vscan.sbatch`. Optional `--exp-phi0`/`--exp-phi90` (experimental files kept outside the repo; `--theta-offset`, default −90) add the experiment and report Pearson r and RMS difference per V |
| `plot_zfAMR.py` | `no_sat_Under90_…` folders under `/home/amsalda/Co3rd_Ta_S2/zfAMR_results_<TAG>/` | per-χ/φ zfAMR overlays. Applies `THETA_OFFSET_DEG = -90` (simulation 148° ↔ experiment 58°) |
| `plot_peaks.py` | `zfAMR_results_<TAG>/` if present, else `zfAMR_FC_results/theta_correct_no_sat_under90/` (or a CLI path, e.g. a χ-sweep folder) | Phase 1: peak tracking vs φ, tensor decomposition, Fourier harmonics, cross-χ summaries |
| `plot_chi_sweep.py` | `chi_sweep_results_<TAG>/` | Phase 2A: 4-peak position/amplitude vs χ, harmonics, heatmap, DOS/spin diagnostics |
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
| `*_tperp0.065_V0.07/`, `job4_tperp_scan_results_V0.07/` (Jobs 1–4) | canonical code of 2026-12-06 | 0.065 | 0.07 | done 2026-12-07; **old 0.7-scaled Co parameters** (t_Co = −0.0434, J_Co = 0.028, μ_Co = 2.545 t_Co) |
| `*_<TAG>/`, e.g. `*_tperp0.065_V0.07_tCo0.062_muCo0.1431/` (Job 1/2/3, KMKtag, zfAMR, χ sweep), `job4_tperp_scan_results_V0.07_<CO_TAG>/` | canonical code | 0.065 | canonical (0.07 provisional) | **to be produced** (literal Luo et al. Co parameters) |
| `job5_Vscan_AMR_results_tperp0.065/`, `job5_Vscan_ARPES_results_tperp0.065/` | Job 5 | 0.065 | scanned | done 2026-12-06 (ARPES npz on the cluster); μ_Co not re-tuned; old 0.7-scaled Co parameters |
| `job5_Vscan_*_results_tperp0.065_<CO_TAG>/` | Job 5 | 0.065 | scanned at fixed μ_Co | optional (e.g. `MU_CO=-0.124`, the μ = 2t_Co variant) |
| `job6_dressedCo_AMR_results_tperp0.065_tCo0.062/`, `job6_dressedCo_ARPES_results_tperp0.065_tCo0.062/` | Job 6 | 0.065 | scanned, μ_Co re-tuned | **to be produced** |

## 5. Running on the cluster

* Workspace `/home/amsalda/Co3rd_Ta_S2/`. Environment: `module load anaconda; source activate my_env`.
  SLURM partition `cpu`, QoS `ymeir`, constraint `cpu256`. **Group limit: 300 CPUs.**
* Submit with `sbatch job1_ablation_spin.sbatch` etc. Logs go to `/home/amsalda/Co3rd_Ta_S2/jobs/`. Plot with the matching `plot_*.sbatch`.
* Every script sets `OPENBLAS/OMP/MKL_NUM_THREADS=1` **before** importing numpy (workers run in a `ProcessPoolExecutor`).
  Keep this when adding scripts.
* Memory (measured at L = 30): one Job 1/Job 4 worker peaks at 2.4 GB, so 15 workers ≈ 36 GB of the 60 GB requested;
  one Job 2/3 worker peaks at 0.9 GB (4 workers ≈ 4 GB of 32 GB). The ARPES plotters peak above 6 GB and request 32 GB;
  `plot_job1` and `plot_job4` request 20 GB. The group limit is 60 GB per job.
* **Recommended order (literal Co parameters):** run Job 6 (`bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh 6`);
  optionally Job 5 at μ = 2t_Co (`MU_CO=-0.124 bash .../submit_pipeline.sh 5`) to compare. Choose V_CoTa and its re-tuned
  `mu_Co` from `Job6_decision_sheet.pdf` / `job6_Vscan_summary.csv` (rerun `plot_job5_Vscan.py --job 6` with the
  experimental curves for correlations), set `V_COTA_DEFAULT` and `MU_CO_DEFAULT` in `canonical_params.py`, then run
  Jobs 1 → 4 (`bash .../submit_pipeline.sh`). `V_COTA=<v>` needs `MU_CO=<value>` too (μ_Co depends on V).
* **`submit_pipeline.sh`** submits the jobs you list (default 1 2 3 4) in that order, chained with SLURM dependencies,
  each followed by its plotter; each step starts when the previous one has ended, which keeps the group under
  300 CPUs. Jobs 5 and 6 submit their AMR and ARPES parts together (176 and 132 CPUs). `DRYRUN=1` previews, `NOPLOT=1` skips the
  plotters, `DEP=afterok` stops the chain if a task fails, `V_COTA=<value>` runs Jobs 1–4 at another V_CoTa.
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

* Choose V_CoTa and the re-tuned `mu_Co` from Job 6 (ideally with the experimental curves passed to
  `plot_job5_Vscan.py --job 6`) and set both defaults in `canonical_params.py` before producing the canonical runs.
* The Job 6 criterion (the paper's 3Q γ-band filling, 0.34 e per Co) is one choice. It reproduces the measured γ_K but
  leaves γ_M ~17 meV too high (as in the paper's own model); μ = 2t_Co matches γ_M and overshoots γ_K by ~17 meV.
  No single μ_Co matches both, because the model's K–M separation of the γ band (~26 meV) is about twice the measured one.
* μ_Ta (2.5 t₁) was chosen for a total filling of 3/4, which is not an experimental constraint. Check the Ta bands
  against Luo et al. Fig. 2e (α/β at M ≈ −0.52/−0.31 eV): at that k our Ta weight sits mostly at −0.8 to −1.0 eV with
  weaker peaks near −0.45 eV; the comparison is complicated by our Ising SOC (4.4× the Lanzara fit) and the 0.28 eV
  exchange field.
* $t_\perp$ treatment: implemented as Job 4 (scan + 5-point Gauss–Legendre $k_z$ average with $t_\perp(0)$ = 0.15), now at the
  canonical V_CoTa ≠ 0; results pending.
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
V_CoTa was then reinstated (`canonical_params.py`, provisional 0.07 eV) and Job 5 (V_CoTa scan of ARPES + AMR) was added.
Job 5 (2026-12-06) showed that V also shifts the Co level; Job 6 and `co_level.py` (2026-12-07) scan V at a fixed dressed Co level.
The same evening the Co parameters were switched to the literal values of Luo et al., Nat. Commun. 17, 3610 (2026)
(t_Co = −0.062, J_Co = 0.04 eV; μ_Co re-tuned to −0.14309 eV at V = 0.07), held in `canonical_params.py`.
