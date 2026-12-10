# COxTAS2: a unified real-space model for ARPES and zero-field AMR in Co$_{1/3}$TaS$_2$

Exact-diagonalization tight-binding + classical-Kondo model of intercalated Co$_{1/3}$TaS$_2$.
One real-space Hamiltonian (two 2H-TaS$_2$ layers plus a √3×√3 Co superlattice on a 30×30
periodic supercell, 4200 spin-resolved states) is used to compute **both**

* **ARPES**: unfolded spectral function $A(\mathbf k,E)$ and vector spin-ARPES, at the Fermi
  level (2D Fermi surface) and along the three superlattice $K_\text{Co}$–$M_\text{Co}$–$K'_\text{Co}$ cuts;
* **transport**: Kubo–Greenwood conductivity tensor, the zero-field anisotropic
  magnetoresistance (zfAMR) $\rho_{xx}(\theta,\phi)$, the Hall response and current-induced spin response.

*Snapshot: 2026-12-08. This README documents the code as committed and the provenance of every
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
| Ta chemical potential | `mu_Ta` | 1.750 | Ta | filling (chosen so that the total filling of the joint model is 3/4) |
| Ising SOC | `lambda_soc` λ | 0.200 | Ta | imaginary NN hopping, opposite sign on A/B (spin–valley locking) |
| Bilayer hopping | `t_Ta_inter` $t_\perp$ | **0.065** (`canonical_params.py`; 0.15 in some earlier runs, §4) | Ta | 3 A–B bonds; form factor 3 at Γ, 1 at M, 0 at K |
| Co hopping | `t_Co` | −0.0434 (= −0.062 $t_1$) | Co | narrow γ band |
| Co chemical potential | `mu_Co` | 2.545·`t_Co` | Co | γ band near 3/4 filling (Martin–Batista nesting); sets the γ-pocket size (§2.4) |
| Co Kondo | `J_Co` | 0.028 (= 0.04 $t_1$) | Co | **double vHs** |
| Co–Ta hybridization | `V_CoTa` | **0.07** (`canonical_params.py`; chosen 2026-12-07 after Job 5) | coupling | Co ↔ 3 A + 3 B Ta neighbours |
| Co-moment → Ta exchange | `J_CoTa` | 0.280 (= 10·`J_Co`) | Ta | **AMR engine** |
| Lorentzian broadening | `eta`, `eta_0` | 0.015 | – | ARPES and Kubo |

**Where the values come from.** $t_1$, λ and $t_\perp$ are taken from ARPES data (Lanzara group). The Co triad
(`t_Co`, `J_Co`, `mu_Co` = 2.545 `t_Co`) is the Co-only 3Q fit of H.-L. Luo et al., Nat. Commun. 17, 3610 (2026),
Eq. (1) (t = −0.062, J = 0.04, μ = 2.545 t), taken in units of $t_1$. `mu_Ta` (total filling 3/4), `J_CoTa` and
`V_CoTa` (zfAMR) are fitted or chosen.

### 2.3 Magnetic textures and field
* `broken_3Q` (flagship, 2-up/2-down): $\mathbf S_{i,0}=(p_1,p_2,p_3)/\sqrt3$ with $p_1=(-1)^x$, $p_2=(-1)^y$, $p_3=(-1)^{x+y}$.
  `symmetric_3Q` (1-up/3-down) is also implemented. Both are regular tetrahedra, $|\chi_\text{sc}|=4/(3\sqrt3)$.
* In-plane remnant canting (Jobs 1 and 2): $\mathbf S'_i=\mathbf S_{i,0}+\chi h_0(\mathbf S_{i,0}\cdot\hat h)\hat h$, normalized, with
  $h_0=h\,g\mu_B$ (`tes_to_ev = 1.1576e-4`). Clockwise sample rotation: $\theta_\text{eff}=-\theta$.
* Out-of-plane canting (Job 3): $S'_z=S_{0,z}+\chi h_z$, normalized.
* Bare electronic Zeeman: **off** in transport (zfAMR is measured at B = 0); **on** in the ARPES jobs.

### 2.4 Canonical parameter choice (December 2026)
* **Single source:** `canonical_params.py` holds `T_PERP` and `V_COTA`. Jobs 1–4, the zero-field ARPES script,
  `main.py`, `archive/chi_sweep.py` and their plotters import it, and every output folder carries both values
  (`TAG`, e.g. `*_tperp0.065_V0.07`), so runs with different values never mix.
* **$t_\perp$ = 0.065 eV** is the canonical *bare* Ta–Ta hopping: the pristine 2H-TaS$_2$ value
  (Luo et al., Nano Lett. 26, 1011 (2026)). Their 150 meV in Co$_{0.33}$TaS$_2$ is a $k_z=0$, Co-dressed value
  (the splitting vanishes at $k_z=\pi/c$); it is tested with the $k_z$-resolved scan of **Job 4**, not used as the bare hopping.
* **`V_CoTa` ≠ 0.** `V_CoTa = 0` keeps the circles inside the Star-of-David triangles in ARPES but ruins the zfAMR
  compared with experiment; `V_CoTa = 0.07` eV (0.1 $t_1$) reproduces it. **Chosen: 0.07 eV** (2026-12-07, after the
  Job 5 scan). `V_COTA=<value>` still overrides it for a one-off run.
* **Dressed Co level (Job 5 analysis, 2026-12-07).** V_CoTa does two separate things. (i) It couples the Co and Ta
  channels; this is what the zfAMR needs. (ii) By level repulsion from the mostly filled Ta band it pushes the Co level
  up by κV², κ ≈ 2.4 eV⁻¹ at the band centre (≈ 3 eV⁻¹ at the band bottom). The γ pockets are shallow (band bottom
  10–25 meV below $E_F$), so V = 0.07 (a ~15 meV shift) cuts the Co filling at h = 0 from 0.34 to 0.13 per Co site and
  removes the circles in the Star-of-David triangles. That is the whole ARPES "cost" of V. Re-tuning `mu_Co` from
  −0.1105 to −0.0957 eV at V = 0.07 restores the V = 0 filling and Fermi surface, and the zfAMR stays that of
  V = 0.07 (shape correlation 0.996 at φ = 0 and 0.96 at φ = 90°; peak-to-peak 96 % vs 110 % at φ = 0; checked
  off-cluster at L = 30, 23 angles). ARPES therefore fixes the *dressed* level $\tilde\varepsilon_\text{Co}=-\mu_\text{Co}+\kappa V^2$,
  not V; the zfAMR fixes V. **Decision (2026-12-07): the canonical model keeps `mu_Co` = 2.545 `t_Co`**; at V = 0.07 the
  γ pockets are mostly empty and the circles are lost. **Job 6** (2026-12-07, evening) runs the same model with
  `mu_Co` = −0.0957 eV (`MU_CO_DRESSED`), the value that restores the V = 0 Co filling and the circles, at all six Job 1
  points, so its zfAMR can be compared with the canonical one (`investigation6_plot.py`). Jobs 1–5 keep 2.545 `t_Co`.
* **"3/4 filling".** In Luo et al. it means the γ band alone, filled up to its M-point vHs (0.5 e per Co for this sign
  of t; their 3Q fit, μ = 2.545 t, holds 0.34 e per Co, "slightly away from 3/4-filling"). `mu_Ta` was instead chosen so
  that the total filling of the joint model (occupied / all states) is 3/4: ν = 0.752 at the canonical point, h = 0.
  A test with the paper's t and J in eV (instead of in units of $t_1$) moved the γ-band bottom to the measured −35 meV
  but changed the φ = 90° zfAMR (the ripple near 135° became a dip), and was reverted.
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

### 2.6 Field dependence and the Co layer (exact statements, checked numerically 2026-12-07)
* **Harmonics.** Transport has no Zeeman term, so $\rho(\theta)$ depends on the field only through the canting
  $c=\chi h\,g\mu_B$ and on $\hat h$ only through $\hat h\otimes\hat h$. Hence period 180°, only even harmonics, and the
  $\cos 2n\theta$ harmonic starts at order $c^n$: as $h\to0$ the AMR is a pure $\cos2\theta$ (two equal maxima in 360°);
  extra maxima need the $c^2, c^3,\dots$ harmonics. Job 7 measures this for the full model.
* **Co layer alone** (no SOC): a global spin rotation leaves its spectrum and charge transport unchanged, so $\rho$ depends
  only on the Gram matrix $G_{ij}=\mathbf S_i\cdot\mathbf S_j$ of the four 3Q sublattices. With
  $a_i=\mathbf S_{0i}\cdot\hat h$ and $\kappa=2c+c^2$: $G_{ij}=(\mathbf S_{0i}\cdot\mathbf S_{0j}+\kappa a_ia_j)/\sqrt{(1+\kappa a_i^2)(1+\kappa a_j^2)}$,
  with $a_0^2=(1+\sin2\theta)/3$, $a_1^2=(1-\sin2\theta)/3$, $a_0a_1=-\cos2\theta/3$, $a_2=-a_1$, $a_3=-a_0$. The bonds along
  $\mathbf A_1$ (30°) and $\mathbf A_2$ (90°) shift by $\mp\kappa\cos2\theta/3$; the two $\mathbf A_1-\mathbf A_2$ bonds by $\pm\sin2\theta$ terms
  that cancel at first order. Prediction: to first order the Co-layer AMR is $\propto c\,\cos(2\phi-30°)\cos2\theta_\text{sim}$,
  so its maxima sit at $\theta_\text{sim}$ = 0°/90° (mod 180°) whatever $J_\text{Co}$ is, and its amplitude vanishes for current at
  $\phi$ = 60°, 150°. **Confirmed exactly at L = 30** (the $\sin2\theta$ part is zero; the $\phi$ dependence follows
  $\cos(2\phi-30°)$ to 3 digits; $A_2\propto c$, $A_4\propto c^2$). $J_\text{Co}$ sets the amplitude ($|A_2|/c$ = 1, 8, 24 % at
  $J_\text{Co}$ = 0.014, 0.028, 0.056 eV with fixed `mu_Co`, which also changes the Co filling: 0.21, 0.34, 0.50) and how
  fast the higher harmonics (extra maxima) grow with $h$ ($A_4/A_2$ at 40 T: 0.06, 0.11, 0.38).
* **Finite-size Hall jumps.** The $T=0$ Fermi-sea part of $\sigma_{xy}^\text{anti}$ jumps when a level of the L = 30 cluster
  crosses $E_F$ as θ varies. Where the AMR is small (Co layer alone, h ≲ 11 T) this adds spurious small maxima;
  `investigation7_plot.py` / `investigation8_plot.py` also report the peaks of the Hall-free $\rho_{xx}$.

## 3. Code map

Each investigation has its own folder, `investigations/investigationN/`, holding its compute script(s), their
sbatch files and its plotter (`investigationN_plot.py` + `.sbatch`). `investigations/README.md` describes what each
investigation asks, runs and found. Investigation N is the former Job N: result folders, figure names and log
lines keep the `jobN` / `JobN` prefix, so the existing results stay valid. The scripts add the repository root to
`sys.path`, so they find `canonical_params.py` from any working directory.

### 3.1 Compute scripts (cluster, SLURM)

| Script | What it computes | Key settings as committed | Output (on cluster) | SLURM | Plotter |
|---|---|---|---|---|---|
| `investigation1_ablation_AMR.py` | **Investigation 1**: T=0 zfAMR + spin response; 14 tasks = `full` (canonical) at h ∈ {11, 40} T × χ ∈ {1, 10, 100} plus 8 ablations at h=40, χ=100 (no_SOC, no_t2_t3, no_t_inter, no_V_CoTa, no_J_Co, no_Co_block, weak_J_CoTa, no_J_CoTa); φ = 0…90° in 15° steps | **t⊥, V_CoTa from `canonical_params.py`**, Zeeman off, Rashba 0, broken_3Q | `job1_ablation_spin_results_<TAG>/Job1_<variant>_broken_3Q_eta0.015_h<h>_chi<chi>/results_*_phi<phi>.json` + `parameters.txt` | `investigation1_ablation_AMR.sbatch` (14 × 17 CPUs, 60 GB) | `investigation1_plot.py` |
| `investigation2_ablation_ARPES.py` | **Investigation 2**: vector spin-ARPES for the 9 variants (as Job 1) at h0_ref, 40 T/θ=0° (trough), 42° (ripple R2), 130° (main peak); χ=100 | canonical t⊥, V_CoTa; in-plane Zeeman on | `job2_ARPES_ablation_results_<TAG>/Job2_<variant>/*.npz` | `investigation2_ablation_ARPES.sbatch` (9 × 5 CPUs, 32 GB) | `investigation2_plot.py` |
| `investigation3_ARPES_hz.py` | **Investigation 3**: vector spin-ARPES for the 9 variants at $h_z$ = 0, +11, +40, −40 T; χ=100 | canonical t⊥, V_CoTa; $\sigma_z$ Zeeman on | `job3_ARPES_finite_hz_results_<TAG>/Job3_<variant>/*.npz` | `investigation3_ARPES_hz.sbatch` (9 × 5 CPUs, 32 GB) | `investigation3_plot.py` |
| `investigation4_tperp_scan.py` | **Investigation 4**: t⊥ scan at the canonical V_CoTa, h=40 T, χ=100. 11 values = the 5 Gauss–Legendre $k_z$ nodes for t⊥(k_z=0)=0.15 (0.0110, 0.0532, 0.1061, 0.1403, 0.1496) + {0, 0.03, 0.065, 0.08, 0.12, 0.15}. Generated from Job 1 (same Hamiltonian, solver and JSON schema) plus per-θ band filling `n_Ta_per_site`, `n_Co_per_site` | canonical V_CoTa, Zeeman off | `job4_tperp_scan_results_V<V_CoTa>/Job4_tperp<value>_broken_3Q_eta0.015_h40.0_chi100/results_Job4_*_phi<phi>.json` | `investigation4_tperp_scan.sbatch` (11 × 17 CPUs, 60 GB) | `investigation4_plot.py` |
| `investigation5_Vscan_AMR.py` | **Investigation 5 (AMR)**: V_CoTa scan at canonical t⊥, h=40 T, χ=100; 8 values V/t₁ = 0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20 (0–0.14 eV). Generated from Job 4 (same solver, schema and filling diagnostics) | t⊥ = 0.065, Zeeman off | `job5_Vscan_AMR_results_tperp0.065/Job5_V<value>_broken_3Q_eta0.015_h40.0_chi100/results_Job5_*_phi<phi>.json` | `investigation5_Vscan_AMR.sbatch` (8 × 17 CPUs, 60 GB) | `investigation5_plot.py` |
| `investigation6_dressedCo_AMR.py` | **Investigation 6 (AMR)**: the canonical model with the dressed-level `mu_Co` = `MU_CO_DRESSED` = −0.0957 eV (`canonical_params.py`) instead of 2.545 `t_Co`, at Job 1's six 'full' points (h = 11, 40 T × χ = 1, 10, 100), all φ. Generated from Job 5 (Job 1 solver and schema + per-θ `n_Ta_per_site`, `n_Co_per_site`) | t⊥ = 0.065, V = 0.07, Zeeman off | `job6_dressedCo_AMR_results_tperp0.065_V0.07_muCo0.0957/Job6_dressed_broken_3Q_eta0.015_h<h>_chi<chi>/results_Job6_dressed_*_phi<phi>.json` (`metadata.mu_Co`) | `investigation6_dressedCo_AMR.sbatch` (6 × 17 CPUs, 60 GB, 6 h) | `investigation6_plot.py` |
| `investigation7_hscan_AMR.py` | **Investigation 7**: number of zfAMR peaks vs preparation field. The Job 6 model at χ = 100, h = 0, 2, 11, 30, 40, 50, 70, 100, 130, 180, 230, 300 T (c = 0 … 3.47; h = 0 is a flat control, h = 2 T the h → 0 limit), all φ | t⊥ = 0.065, V = 0.07, `mu_Co` = −0.0957, Zeeman off | `job7_hscan_results_tperp0.065_V0.07_muCo0.0957/Job7_dressed_broken_3Q_eta0.015_h<h>_chi100/results_Job7_dressed_*_phi<phi>.json` (`metadata.c_canting`) | `investigation7_hscan_AMR.sbatch` (12 × 17 CPUs, 60 GB) | `investigation7_plot.py` |
| `investigation8_construction_AMR.py` | **Investigation 8**: construction instead of ablation at h = 40 T, χ = 100: C1 Co layer only (both Ta layers removed) → C2 + Ta A (with $J_\text{CoTa}$; C2a without it; C2B = Ta B instead) → C3 both layers ($t_\perp$ = V = 0) → C4 + $t_\perp$ 0.016 … 0.065 (V = 0) or C5 + V 0.0175 … 0.07 ($t_\perp$ = 0; `mu_Co`(V) = 2.545 `t_Co` + κV², κ = 3.01 eV⁻¹, so the dressed Co level is fixed); plus C1 at $J_\text{Co}$ = 0.014, 0.056. A removed layer has its rows/columns cleared in H, Vx, Vy and on-site +50 eV | as listed | `job8_construction_results_tperp0.065_V0.07/Job8_<variant>_broken_3Q_eta0.015_h40.0_chi100/results_Job8_*_phi<phi>.json` (`metadata.ta_layers`) | `investigation8_construction_AMR.sbatch` (15 × 17 CPUs, 60 GB) | `investigation8_plot.py` |
| `investigation6_dressedCo_ARPES.py` | **Investigation 6 (ARPES)**: the same model, Job 2 snapshots (h0_ref, h40_th0, h40_th42, h40_th130); the npz files also store `mu_Co` and the Co-only map `A_2D_Co` (γ pockets) | t⊥ = 0.065, V = 0.07; Zeeman on for h ≠ 0 | `job6_dressedCo_ARPES_results_tperp0.065_V0.07_muCo0.0957/Job6_dressed/ARPES_dressed_<snapshot>.npz` | `investigation6_dressedCo_ARPES.sbatch` (1 × 5 CPUs, 32 GB, 2 h) | `investigation6_plot.py` |
| `investigation6_co_level.py` | **Investigation 6**, not called by any script: documents how `MU_CO_DRESSED` was found (`calibrate_mu_co`: re-tune `mu_Co` to a target Co filling; `co_filling`) | – | – | – | – |
| `investigation9_ripples_AMR.py` | **Investigation 9**: anatomy of the ripple bunch R1–R3 (φ = 0). 16 tasks at χ = 100, 2° steps: full model at 40 T; η = 0.010/0.020 at 50 T; $t_\perp$ × V grid (3 × 3, dressed Co level fixed) at 50 T; exchange projections (`exch_Ta`, `exch_Co` ∈ full/z/xy). Task set `L36` (env `INV9_SET=L36`, `COXTAS_L=36`): full model at 40 and 50 T. Stores `omega_T0` | investigation 6 model | `investigation9_ripples_results_<TAG>_muCo0.0957/Inv9_<task>_..._L<L>/` | `investigation9_ripples_AMR(.sbatch, _L36.sbatch)` | `investigation9_plot.py` |
| `investigation10_canting_series_AMR.py` | **Investigation 10**: canting series, h = 1, 4, 20, 25, 35, 45, 55, 60 T at χ = 100, 2° steps; stores `omega_T0` | investigation 6 model | `investigation10_canting_series_results_<TAG>_muCo0.0957/` | `investigation10_canting_series_AMR.sbatch` | `investigation10_plot.py` |
| `investigation11_Jco_scan_ARPES.py` | **Investigation 11**: $J_\text{Co}$ scan of the ARPES fingerprints at h = 0. $J_\text{Co}/|t_\text{Co}|$ = 0, 1, 2, 4, 7, 10, 15 + canonical 0.028 eV; textures 3Q (broken), 1Q stripe, 2Q (120°) as in `KMKtag_AND_ARPES_hightenedkondo.py`. Generated from the investigation 6 ARPES script (same Hamiltonian); npz files add the Co-only cuts `A_Co_<cut>`, `n_Co_per_site`, `J_Co`, `J_over_tCo` | investigation 6 model, $J_\text{CoTa}$ = 0.28 fixed, no Zeeman | `investigation11_Jco_scan_ARPES_results_<TAG>_muCo0.0957/Inv11_<J>/ARPES_<J>_<texture>.npz` | `investigation11_Jco_scan_ARPES.sbatch` (8 × 4 CPUs, 16 GB, 1 h) | `investigation11_plot.py` |
| `investigation12_tCo_Jco_scan_ARPES.py` | **Investigation 12**: double-vHs splitting vs $J_\text{Co}$ and $t_\text{Co}$ at h = 0: $|t_\text{Co}|/t_1$ = 0.055, 0.060, 0.062, 0.070, 0.075 × $J_\text{Co}/|t_\text{Co}|$ = 0, 1, 2; textures 3Q, 1Q, 2Q (120°); $\mu_\text{Co}$ = 2.545 $t_\text{Co}$ + κV² (env `INV12_MU=scaled`, default) or −0.0957 eV (`fixed`). Generated from investigation 11 | investigation 6 model, $J_\text{CoTa}$ = 0.28 fixed, no Zeeman | `investigation12_tCo_Jco_scan_ARPES_results_<TAG>_mu<scaled\|fixed>/Inv12_t<t>_J<J>/ARPES_t<t>_J<J>_<texture>.npz` | `investigation12_tCo_Jco_scan_ARPES.sbatch` (15 × 4 CPUs, 16 GB); part 2 `investigation12_Jcanon.sbatch` (`INV12_SET=Jcanon`: the five $t_\text{Co}$ at canonical $J_\text{Co}$, 5 × 4 CPUs, folder suffix `_Jcanon`); part 3 `investigation12_Jcanon_wide.sbatch` (`INV12_T=wide`: $|t_\text{Co}|/t_1$ = 0.04, 0.062, 0.08, 0.10, 0.12 at canonical $J_\text{Co}$, suffix `_Jcanon_twide`; launcher step `12w`) | `investigation12_plot.py`, `investigation12_summaries.py` |
| `investigation5_Vscan_ARPES.py` | **Investigation 5 (ARPES)**: the same 8 V_CoTa values; Job 2 snapshots (h = 0 for comparison with ARPES at $E_F$, plus 40 T at 0/42/130°). Generated from Job 2; the npz files also store `V_CoTa`, `t_Ta_inter` | t⊥ = 0.065; Zeeman on for h ≠ 0 | `job5_Vscan_ARPES_results_tperp0.065/Job5_V<value>/ARPES_V<value>_<snapshot>.npz` | `investigation5_Vscan_ARPES.sbatch` (8 × 5 CPUs, 32 GB) | `investigation5_plot.py` |
| `KMKtag_AND_ARPES_hightenedkondo.py` | Zero-field ARPES for 3Q (tetrahedral), 1Q (stripe) and 120° textures: dashboards + `Summary_DoubleVHS_3Q_1Q_2Q_*.pdf` | canonical t⊥, V_CoTa (before the switch, output dir, V and t⊥ were edited by hand between runs; §4) | `JointModel_Coupled_NNNN_K0MK0tag_Superlattice_rotated_<TAG>/` | – | built in |
| `KMKtag_AND_ARPES_hightenedkondo_withVcota.py` | Older version of the above (3Q vs 1Q only) | t⊥=0.065, V=0.07 | `JointModel_…_Superlattice_rotated/` | – | built in |
| `main.py` | T=0 canted-3Q zfAMR + Hall (AHE/PHE split), 72 tasks: h ∈ {11, 30, 40, 50} × χ ∈ {1, 10, 100} × 6 θ-chunks; φ = 0…90° | canonical t⊥, V_CoTa; $J_\text{CoTa}$=10 $J_\text{Co}$, broken_3Q, `p_sat=None` (no saturation) | `zfAMR_results_<TAG>/no_sat_Under90_JointModel_Transport_T0_Canted_broken_3Q_eta0.015_h<h>/` (relative to cwd). Pre-switch runs: `zfAMR_FC_results/theta_correct_no_sat_under90/` | (sbatch not in repo) | `archive/plot_zfAMR.py`, `archive/plot_peaks.py` |
| `main_good_results_pre9_11.py` | Earlier version of `main.py`, kept as the provenance anchor of the original zfAMR results; runs broken_3Q **and** symmetric_3Q; φ ∈ {0, 90, 120, 180, 240, 270} | t⊥=0.065, V=0.07 | `JointModel_Transport_T0_Canted_<cfg>_eta0.015_h<h>/` | – | `archive/plot_zfAMR.py` (older folder pattern) |
| `archive/chi_sweep.py` | Phase 2A dense χ sweep: 17 χ values from 1 to 175; tasks 1–17 broken_3Q, 18–34 symmetric_3Q; also writes DOS, net spin, chirality and canting diagnostics | canonical t⊥, V_CoTa | `chi_sweep_results_<TAG>/no_sat_Under90_…_h<h>/` | (sbatch not in repo) | `archive/plot_chi_sweep.py`, `archive/plot_peaks.py` |
| `archive/SpinDynamics_MC.py` | Phase 2 detour: classical Metropolis MC on the Co lattice (6-term model: $J_1,J_2,D,B_\text{bq},K,\mathbf H$) for FC/ZFC/hysteresis | 5000 sweeps | `Spin_phase_diagram_MC_5000sweeps___newLogic_mstag0_4/` | – | – |

Shared helpers: `canonical_params.py` (canonical `T_PERP`, `V_COTA`, folder `TAG`; env `V_COTA` overrides) and
`submit_pipeline.sh` (ordered submission with dependencies, §5).

### 3.2 Plotting and analysis

| Script | Reads | Produces |
|---|---|---|
| `investigation1_plot.py` | `job1_ablation_spin_results_<TAG>/` | `plots/spin_vs_AMR/`, `plots/ablation_summary/` (AMR grid, Hall grid, scorecard, `ablation_summary_table.csv`). AMR$_{xx}$ = (ρ − ⟨ρ⟩)/⟨ρ⟩ |
| `investigation2_plot.py` | `job2_ARPES_ablation_results_<TAG>/` | `plots/2D_vector_spin/`, `plots/1D_vector_spin/`, `plots/ablation_summaries/` (incl. `Bridge_FullModel_ARPES_to_AMR.pdf`). Peaks above 6 GB of memory; its sbatch requests 32 GB |
| `investigation3_plot.py` | `job3_ARPES_finite_hz_results_<TAG>/` | the same layout, plus `Bridge_FullModel_hz_Evolution.pdf` and `Bridge_noVcota_hz_Evolution.pdf` |
| `investigation4_plot.py` | `job4_tperp_scan_results_V<V_CoTa>/` (or a CLI path) | `plots/Job4_AMR_vs_tperp.pdf`; `Job4_Diagnostics_vs_tperp.pdf` (peak-to-peak, main-peak angle, shape correlation with t⊥=0.065, ⟨ρ⟩, DOS$_\text{Ta/Co}(E_F)$, filling); `Job4_kz_average.pdf` (σ averaged over the Gauss–Legendre nodes, then inverted); `job4_tperp_summary.csv` |
| `investigation5_plot.py` | `job5_Vscan_AMR_results_tperp0.065/` + `job5_Vscan_ARPES_results_tperp0.065/` | `plots/Job5_decision_sheet.pdf` (one row per V_CoTa: A(k, E_F) at h=0, the 0/60/120° cuts, AMR at φ=0 and 90°); `Job5_ARPES_vs_V.pdf` (large ARPES panels, one colour scale per column: A(k, E_F), a zoom on one K_Co corner, the 0° cut); `Job5_AMR_vs_V.pdf`; `Job5_metrics_vs_V.pdf`; `job5_Vscan_summary.csv`. Sbatch: `investigation5_plot.sbatch`. Optional `--exp-phi0`/`--exp-phi90` (experimental files kept outside the repo; `--theta-offset`, default −90) add the experiment and report Pearson r and RMS difference per V |
| `investigation7_plot.py` | `job7_hscan_results_tperp0.065_V0.07_muCo0.0957/` | `plots/Job7_AMR_vs_h_phi{0,90}.pdf` (one panel per h, peaks marked); `Job7_peaks_vs_h.pdf` (number of maxima, positions with heights, peak-to-peak, harmonics vs c on log-log axes with $c^n$ guides); `Job7_peak_count_map.pdf` (maxima vs h and φ); `job7_summary.csv` (also Hall-free peaks). `--no-hall`, `--exp-phi0/--exp-phi90` (drawn at 11 T), `--theta-offset`. Sbatch: `investigation7_plot.sbatch` |
| `investigation8_plot.py` | `job8_construction_results_tperp0.065_V0.07/` + Job 6 (full model) | `plots/Job8_ladder.pdf`; `Job8_channels.pdf` (V = 0: C3 = Co + Ta A + Ta B exactly; each channel's AMR and share of $\sigma_{xx}$); `Job8_tperp_scan.pdf`, `Job8_V_scan.pdf` (curves; peak-to-peak, main peak and correlation with the full model and with C3); `Job8_JCo.pdf`; `job8_summary.csv`. Sbatch: `investigation8_plot.sbatch` |
| `investigation6_plot.py` | `job6_dressedCo_*_results_tperp0.065_V0.07_muCo0.0957/` + the canonical `job1_ablation_spin_results_tperp0.065_V0.07/` (Job1_full) and `job2_ARPES_ablation_results_tperp0.065_V0.07/` (Job2_full) | `plots/Job6_AMR_vs_canonical.pdf` (six (h, χ) rows × φ = 0, 90°, canonical vs dressed); `Job6_AMR_all_phi_h40_chi100.pdf`; `Job6_ARPES_vs_canonical_<snapshot>.pdf` (A(k, E_F), K_Co-corner zoom, Co-only map, 0/60/120° cuts; one colour scale per column); `job6_summary.csv` (per h, χ, φ: peak-to-peak, main peak, correlation, RMS difference, ⟨ρ⟩, Co filling). `--snapshot`, `--exp-phi0/--exp-phi90`, `--theta-offset` as in `investigation5_plot.py`. Sbatch: `investigation6_plot.sbatch` (h0_ref and h40_th130) |
| `investigation9_plot.py` | investigation 9 results | `plots/Inv9_ripple_anatomy.pdf`, `Inv9_robustness.pdf`, `Inv9_coupling_grid.pdf`, `Inv9_projection.pdf`, `Inv9_torque.pdf`, `investigation9_summary.csv` (options `--main-L`, `--check-L`) |
| `investigation10_plot.py` | investigations 10, 7 and 6 (φ = 0 JSON, Hall-free) | `plots/Inv10_harmonics_vs_c.pdf`, `Inv10_coefficients.pdf`, `Inv10_ripple_birth.pdf`, `investigation10_summary.csv`, `investigation10_coefficients.csv` |
| `investigation11_plot.py` | investigation 11 npz files | `plots/Summary_DoubleVHS_3Q_1Q_2Q_<J>.pdf` (reference layout, computed badges), `Inv11_FermiSurface_vs_Jco.pdf`, `Inv11_FermiSurface_Co_vs_Jco.pdf`, `Inv11_cuts_vs_Jco_<texture>(_wide).pdf`, `Inv11_EDC_at_M.pdf`, `Inv11_doubleVHS_map.pdf`, `Inv11_gap_and_filling_vs_Jco.pdf`, `investigation11_doubleVHS.csv`. Sbatch: `investigation11_plot.sbatch` |
| `investigation12_plot.py` | investigation 12 npz files (imports the criterion of `investigation11_plot.py`) | `plots/Inv12_cuts_grid_<texture>.pdf`, `Inv12_splitting_vs_J_and_tCo.pdf`, `Inv12_vHs_shape_vs_J_and_tCo.pdf`, `Inv12_band_vs_tCo.pdf`, `Inv12_doubleVHS_map.pdf`, `Inv12_FermiSurface_3Q.pdf`, `investigation12_splitting.csv`, `investigation12_fit.csv`, `investigation12_shape.csv`. Sbatch: `investigation12_plot.sbatch` |
| `investigation12_summaries.py` | investigation 12 part 2 (`_Jcanon`) + investigation 11 | `<_Jcanon folder>/plots/Inv12_Summary_DoubleVHS_tCo_and_Jco_scans.pdf`: Summary_DoubleVHS pages of the $t_\text{Co}$ scan at canonical $J_\text{Co}$ and of the $J_\text{Co}$ scan at canonical $t_\text{Co}$, each opened by an overview page. Run by `investigation12_plot.sbatch` |
| `amr_tools.py` (investigations/) | – | shared helpers: Hall-free ρ along any φ from the crystal-frame σ, harmonics, maxima, harmonic truncation order, mirror and period splits, 3-domain average, torque |
| `archive/plot_zfAMR.py` | `no_sat_Under90_…` folders under `/home/amsalda/Co3rd_Ta_S2/zfAMR_results_<TAG>/` | per-χ/φ zfAMR overlays. Applies `THETA_OFFSET_DEG = -90` (simulation 148° ↔ experiment 58°) |
| `archive/plot_peaks.py` | `zfAMR_results_<TAG>/` if present, else `zfAMR_FC_results/theta_correct_no_sat_under90/` (or a CLI path, e.g. a χ-sweep folder) | Phase 1: peak tracking vs φ, tensor decomposition, Fourier harmonics, cross-χ summaries |
| `archive/plot_chi_sweep.py` | `chi_sweep_results_<TAG>/` | Phase 2A: 4-peak position/amplitude vs χ, harmonics, heatmap, DOS/spin diagnostics |
| `archive/plot_zfAMR_finite_T.py` | older finite-T (MC-coupled) zfAMR JSONs | legacy, August 2026 |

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
| `zfAMR_FC_results/theta_correct_no_sat_under90/` | `main.py` + `archive/plot_zfAMR.py`/`archive/plot_peaks.py` | 0.065 | 0.07 | headline zfAMR overlay, φ-tracking, harmonics (h = 11, 40 T) |
| `chi_sweep_results/` | `archive/chi_sweep.py` + plotters | 0.065 | 0.07 | only broken_3Q is in the local mirror |
| `___paper_results/` | copies for the ARPES manuscript | mixed | 0 | the two `no_V_CoTa` plots are t⊥=0.065 (canonical); `Summary_DoubleVHS_…_20261201_003642` is the t⊥=0.15 version |
| `job1_ablation_spin_results_tperp0.065_V0.07/`, `job2_ARPES_ablation_results_tperp0.065_V0.07/`, `job3_ARPES_finite_hz_results_tperp0.065_V0.07/` | Investigations 1–3 | 0.065 | 0.07 | **canonical results**, done 2026-12-07 |
| `job4_tperp_scan_results_V0.07/` | Investigation 4 | scanned | 0.07 | done 2026-12-07 |
| `zfAMR_results_<TAG>/`, `chi_sweep_results_<TAG>/`, `JointModel_…_rotated_<TAG>/` | `main.py`, `archive/chi_sweep.py`, KMKtag | 0.065 | 0.07 | not rerun: `zfAMR_FC_results/theta_correct_no_sat_under90/` and `chi_sweep_results/` already have the canonical parameters, and `archive/plot_zfAMR.py` / `archive/plot_peaks.py` / `archive/plot_chi_sweep.py` fall back to them |
| `job5_Vscan_AMR_results_tperp0.065/`, `job5_Vscan_ARPES_results_tperp0.065/` | Investigation 5 | 0.065 | scanned | done 2026-12-06 (ARPES npz on the cluster); μ_Co not re-tuned |
| `job7_hscan_results_tperp0.065_V0.07_muCo0.0957/` | Investigation 7 | 0.065 | 0.07, `mu_Co` = −0.0957 | done 2026-12-08 |
| `job8_construction_results_tperp0.065_V0.07/` | Investigation 8 | 0 … 0.065 | 0 … 0.07 | done 2026-12-08 |
| `job6_dressedCo_AMR_results_tperp0.065_V0.07_muCo0.0957/`, `job6_dressedCo_ARPES_results_tperp0.065_V0.07_muCo0.0957/` | Investigation 6 | 0.065 | 0.07, `mu_Co` = −0.0957 | done 2026-12-07 |

## 5. Running on the cluster

* Workspace `/home/amsalda/Co3rd_Ta_S2/`. Environment: `module load anaconda; source activate my_env`.
  SLURM partition `cpu`, QoS `ymeir`, constraint `cpu256`. **Group limit: 300 CPUs.**
* Submit with `bash submit_pipeline.sh N …` (below), or by hand from the workspace root, e.g.
  `sbatch investigations/investigation7/investigation7_hscan_AMR.sbatch`. Logs go to `/home/amsalda/Co3rd_Ta_S2/jobs/`.
  Plot with the investigation's `investigationN_plot.sbatch`.
* Every script sets `OPENBLAS/OMP/MKL_NUM_THREADS=1` **before** importing numpy (workers run in a `ProcessPoolExecutor`).
  Keep this when adding scripts.
* Memory (measured at L = 30): one Job 1/Job 4 worker peaks at 2.4 GB, so 15 workers ≈ 36 GB of the 60 GB requested;
  one Job 2/3 worker peaks at 0.9 GB (4 workers ≈ 4 GB of 32 GB). The ARPES plotters peak above 6 GB and request 32 GB;
  `investigation1_plot` and `investigation4_plot` request 20 GB. The group limit is 60 GB per job.
* **Status (2026-12-09):** investigations 1–8 are done; their results are the folders marked in §4, and every
  plotter's default path points at them. Investigations 9 (ripple anatomy) and 10 (canting series) are running
  (`submit_pipeline.sh 9 10`). Investigations 11 ($J_\text{Co}$ scan, 32 CPUs) and 12 ($t_\text{Co}$ × $J_\text{Co}$ grid, 60 CPUs) of the ARPES
  fingerprints are ready, each under an hour: `bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh 11 12`. They do not depend on 9 or 10 and start beside them only when the CPUs are free.
* **`submit_pipeline.sh`** submits the investigations you list (default 1 2 3 4) in that order, chained with SLURM dependencies,
  each followed by its plotter; each step starts when the previous one has ended, which keeps the group under
  300 CPUs. Investigations 5 and 6 submit their AMR and ARPES parts together (176 and 107 CPUs). `DRYRUN=1` previews, `NOPLOT=1` skips the
  plotters, `DEP=afterok` stops the chain if a task fails, `V_COTA=<value>` runs investigations 1–4 at another V_CoTa.
* **Folder layout (2026-12-10):** results of investigations 1–8 (`jobN_…_results…`) are in
  `investigations/old_investigations_named_jobs/`; those of 9–12 at the root; `chi_sweep_results` and the `JointModel_…`
  folders in `zfAMR_FC_results/`. The cluster mirrors this (`cluster_tools/`, runbook in the Claude project).
* Output paths are **hardcoded absolute cluster paths** (`/home/amsalda/Co3rd_Ta_S2/...`). `main.py` and `archive/chi_sweep.py`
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

* `mu_Co` = −0.0957 eV at V = 0.07 restores the γ pockets; the off-cluster check at h = 40 T, χ = 100 (L = 30, 23 angles)
  kept the zfAMR shape (correlation 0.996 / 0.96 at φ = 0 / 90°). Investigation 6 confirmed it at all six investigation-1 points (correlation ≥ 0.91 at every φ).
* Measured γ-band energies (Luo et al., Fig. 2e): γ_K ≈ −35 meV, γ_M ≈ −23 meV. The canonical model, V = 0.07, h = 0,
  gives γ_K ≈ −7.5 meV and the lowest γ_M state above $E_F$.
* $t_\perp$ treatment: implemented as Job 4 (scan + 5-point Gauss–Legendre $k_z$ average with $t_\perp(0)$ = 0.15), now at the
  canonical V_CoTa ≠ 0; done 2026-12-07 (`job4_tperp_scan_results_V0.07/plots/`).
* `THETA_OFFSET_DEG = -90` in `archive/plot_zfAMR.py`/`archive/plot_peaks.py` aligns simulation and experiment. It needs a geometric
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

Earlier commits (June–July 2026) contain the legacy scripts and the first `main.py`, `archive/chi_sweep.py` and `archive/SpinDynamics_MC.py`.
The snapshot commits of 2026-12-06 add every script and SLURM file that produced the current results, unchanged,
plus this README and `.gitignore`. They are tagged `snapshot-2026-12-06`.
The canonical switch (V_CoTa = 0, bare t⊥ = 0.065) and Job 4 (t⊥ scan) were added in the commits that follow that tag.
V_CoTa was then reinstated (`canonical_params.py`, provisional 0.07 eV) and Job 5 (V_CoTa scan of ARPES + AMR) was added.
Job 5 (2026-12-06) showed that V also shifts the Co level; Job 6 and `investigation6_co_level.py` (2026-12-07) scan V at a fixed dressed Co level.
On 2026-12-07 the canonical model was fixed at the parameters of the current results (V_CoTa = 0.07, `mu_Co` = 2.545 `t_Co`).
A switch to the literal Luo et al. Co parameters (commit `db80d88`) was reverted (`71b2479`). The V-scan version of Job 6 was
never run; Job 6 was then redefined as the canonical model with `mu_Co` = −0.0957 eV at Job 1's six points.
Jobs 7 (peaks vs field) and 8 (construction of the model term by term) were added the same night.
On 2026-12-08 the job scripts, their sbatch files and plotters moved to `investigations/investigationN/` (investigation N = former Job N); `submit_pipeline.sh` takes the same numbers.
