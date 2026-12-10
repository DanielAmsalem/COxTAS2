# Investigations

Each numbered folder holds one investigation of the Co$_{1/3}$TaS$_2$ model: its compute script(s), their SLURM
files, and a plotter (`investigationN_plot.py` + `investigationN_plot.sbatch`).

- **Run** from the workspace root with `bash submit_pipeline.sh N [M ...]`. The launcher chains the investigations
  with SLURM dependencies and runs each plotter after its compute job. By hand:
  `sbatch investigations/investigationN/<file>.sbatch`.
- **Parameters** come from `canonical_params.py` in the repository root (`T_PERP`, `V_COTA`, `MU_CO_DRESSED`, `TAG`).
  Each script adds the root to `sys.path`, so it runs from any working directory.
- **Outputs** go to absolute cluster paths, `/home/amsalda/Co3rd_Ta_S2/<results folder>/`. Investigation N is the former
  Job N, so results folders, figure names and log lines keep the `jobN` / `JobN` prefix. Logs: `/home/amsalda/Co3rd_Ta_S2/jobs/`.
- **Results of investigations 1–8** (the `jobN_…_results…` folders, from when they were Job N) live in
  `investigations/old_investigations_named_jobs/`; every script and plotter points there. Investigations 9–12 write
  their results folders at the workspace root. Results that are not from a Job / Investigation (`chi_sweep_results`,
  `JointModel_…`) are in `zfAMR_FC_results/`.
- **Conventions:**
  - Model: L = 30 (2 Ta layers + √3×√3 Co, 4200 states).
  - Field and texture: broken-3Q texture with in-plane canting $c=\chi h\,g\mu_B$; no Zeeman term in transport.
  - AMR: $(\rho-\langle\rho\rangle)/\langle\rho\rangle$; "p-t-p" is its peak-to-peak.
  - Angles: in the experimental frame $\theta_\text{exp}=\theta_\text{sim}-90°$ unless stated.
  - Default point: h = 40 T, χ = 100.

| N | Question | Compute (tasks × CPUs) | Results folder |
|---|---|---|---|
| 1 | Which Hamiltonian terms does the zfAMR need? | `investigation1_ablation_AMR` (14 × 17) | `job1_ablation_spin_results_tperp0.065_V0.07/` |
| 2 | Which terms make the ARPES fingerprints? | `investigation2_ablation_ARPES` (9 × 5) | `job2_ARPES_ablation_results_tperp0.065_V0.07/` |
| 3 | ARPES under an out-of-plane field | `investigation3_ARPES_hz` (9 × 5) | `job3_ARPES_finite_hz_results_tperp0.065_V0.07/` |
| 4 | What does $t_\perp$ do, and does the measured 150 meV fit after a $k_z$ average? | `investigation4_tperp_scan` (11 × 17) | `job4_tperp_scan_results_V0.07/` |
| 5 | What does $V_\text{CoTa}$ do to ARPES and the AMR? | `investigation5_Vscan_AMR` (8 × 17), `investigation5_Vscan_ARPES` (8 × 5) | `job5_Vscan_{AMR,ARPES}_results_tperp0.065/` |
| 6 | Does the dressed Co level ($\mu_\text{Co}$ = −0.0957 eV) restore the γ pockets and keep the AMR? | `investigation6_dressedCo_AMR` (6 × 17), `investigation6_dressedCo_ARPES` (1 × 5) | `job6_dressedCo_{AMR,ARPES}_results_tperp0.065_V0.07_muCo0.0957/` |
| 7 | How do the number and positions of AMR peaks grow with the field? | `investigation7_hscan_AMR` (12 × 17) | `job7_hscan_results_tperp0.065_V0.07_muCo0.0957/` |
| 8 | Building the model term by term: which term makes which feature? | `investigation8_construction_AMR` (15 × 17) | `job8_construction_results_tperp0.065_V0.07/` |
| 9 | What makes the ripple bunch R1–R3 of the φ = 0 AMR? | `investigation9_ripples_AMR` (16 × 17), `investigation9_ripples_AMR_L36` (2 × 10) | `investigation9_ripples_results_tperp0.065_V0.07_muCo0.0957/` |
| 10 | How does the canting build up the harmonics that make the ripples? | `investigation10_canting_series_AMR` (8 × 17) | `investigation10_canting_series_results_tperp0.065_V0.07_muCo0.0957/` |
| 11 | How does the size of $J_\text{Co}$ change the Fermi surface and the double vHs of 3Q, 1Q and 2Q (120°)? | `investigation11_Jco_scan_ARPES` (8 × 4) | `investigation11_Jco_scan_ARPES_results_tperp0.065_V0.07_muCo0.0957/` |
| 12 | How does the double-vHs splitting depend on both $J_\text{Co}$ and $t_\text{Co}$? | `investigation12_tCo_Jco_scan_ARPES` (15 × 4) | `investigation12_tCo_Jco_scan_ARPES_results_tperp0.065_V0.07_muscaled/` |

From investigation 9 on, results folders and figures carry the `investigationN` / `InvN` prefix. Shared analysis
helpers (harmonics, maxima, symmetry splits, Hall-free ρ, domain average, torque) are in `investigations/amr_tools.py`.

Group limit: 300 CPUs. AMR tasks request 60 GB each (15 workers × 2.4 GB measured); ARPES tasks request 32 GB.
Plotters use 1 CPU and 16–32 GB.

---

## Investigation 1: ablations, zfAMR
- **Runs (14 tasks):**
  - `full` at h ∈ {11, 40} T × χ ∈ {1, 10, 100};
  - 8 ablations at 40 T, χ = 100: no_SOC, no_t2_t3, no_t_inter, no_V_CoTa, no_J_Co, no_Co_block, weak_J_CoTa ($J_\text{CoTa}=J_\text{Co}$) and no_J_CoTa.
  - $\mu_\text{Co}$ = 2.545 $t_\text{Co}$.
  - Every task covers 45 θ values on [0°, 180°), mirrored to 360°, at all φ; it records spin and current-spin responses as well.
- **Plotter:** AMR and Hall ablation grids, a scorecard, `ablation_summary_table.csv`, and spin-vs-AMR panels.
- **Result:**
  - Full model: p-t-p 110 / 51 % (φ = 0 / 90°).
  - $J_\text{CoTa}$ is the engine: 3.4 % without it.
  - $J_\text{Co}$ hardly matters: 99 / 49 %.
  - $V_\text{CoTa}$ sets the shape: 93 / 77 % without it, with the peaks moved.
  - SOC and $t_2/t_3$ keep the AMR mostly 2-fold.

## Investigation 2: ablations, ARPES
- **Runs:** vector spin-ARPES ($A$, $S_{x,y,z}$) for the same 9 variants, at four snapshots:
  - h = 0;
  - 40 T at θ_sim = 0°, 42° and 130° (trough, ripple, main peak).
  - Each snapshot gives a 2D map at $E_F$ and the three $K_\text{Co}$–$M_\text{Co}$–$K'_\text{Co}$ cuts. Zeeman on.
- **Plotter:** 2D and 1D vector-spin grids, ablation summaries, the ARPES↔AMR bridge figure, `job2_ARPES_spin_summary.csv`.
- **Result:**
  - $J_\text{Co}$ makes the double vHs: without it, a single dome at $M_\text{Co}$ on all three cuts.
  - $J_\text{CoTa}$ leaves the double vHs and the Star-of-David network unchanged. It only adds faint Ta spots at $E_F$.

## Investigation 3: ARPES at finite $h_z$
- **Runs:** the 9 variants at $h_z$ = 0, +11, +40, −40 T (χ = 100, $\sigma_z$ Zeeman on).
- **Plotter:** the investigation 2 layout, plus the $h_z$-evolution bridge figures.
- **Use:** the ±$h_z$ asymmetry of a fixed-chirality 3Q state. It needs $V_\text{CoTa}$.

## Investigation 4: $t_\perp$ scan and $k_z$ average
- **Runs:**
  - 11 values of $t_\perp$ (40 T, χ = 100, V = 0.07): {0, 0.03, 0.065, 0.08, 0.12, 0.15};
  - plus the 5 Gauss–Legendre $k_z$ nodes for $t_\perp(k_z{=}0)$ = 0.15.
- **Plotter:** AMR vs $t_\perp$, diagnostics (p-t-p, main peak, correlation with 0.065, DOS, fillings), the $k_z$-averaged AMR, and `job4_tperp_summary.csv`.
- **Result:**
  - The shape is stable up to $t_\perp\approx$ 0.08 eV (correlation ≥ 0.97 at φ = 0) and reorganizes above ≈ 0.11 eV.
  - The $k_z$ average of the measured 0.15 eV recovers the 0.065 shape (correlation 0.88 / 0.71).

## Investigation 5: $V_\text{CoTa}$ scan
- **Runs:** 8 values, $V/t_1$ = 0 … 0.2 (0–0.14 eV), with $\mu_\text{Co}$ fixed.
  - AMR part: 40 T, χ = 100.
  - ARPES part: the investigation 2 snapshots.
- **Plotter:** a decision sheet (one row per V: $E_F$ map, cuts, AMR), ARPES vs V, AMR vs V, `job5_Vscan_summary.csv`. The experimental overlay is optional.
- **Result:**
  - V sets the AMR shape: correlation with V = 0.07 is 0.77 at V = 0 and 0.99 at 0.0875 (φ = 0).
  - V also raises the Co level by ≈ κV²: $n_\text{Co}$ falls from 0.36 to 0.12 per Co at V = 0.07, emptying the γ pockets.

## Investigation 6: dressed Co level
- **Runs:**
  - AMR: the canonical model with $\mu_\text{Co}$ = `MU_CO_DRESSED` = −0.0957 eV at the six investigation 1 `full` points.
  - ARPES: the investigation 2 snapshots plus the Co-only map $A_\text{Co}(\mathbf k,E_F)$.
  - `investigation6_co_level.py` is a helper that is not submitted; it documents how −0.0957 eV was found (equal Co filling at V = 0.07 and V = 0).
- **Plotter:** AMR against investigation 1 `full`, all-φ panels, ARPES against investigation 2 `full`, `job6_summary.csv`.
- **Result:**
  - $n_\text{Co}$ = 0.34, and the γ pockets / circles are back.
  - The zfAMR is kept: correlation ≥ 0.91 at every (h, χ, φ). At 40 T, χ = 100: 0.996 / 0.959, p-t-p 97 / 44 %, main peak at θ_exp = 42° (φ = 0).
  - This is the base model of investigations 7 and 8.

## Investigation 7: AMR peaks vs field
- **Runs:** the investigation 6 model at χ = 100, h = 0, 2, 11, 30, 40, 50, 70, 100, 130, 180, 230, 300 T (c = 0 … 3.47), all φ.
  - h = 0 is a flat control (exactly zero AMR); 2 T gives the h → 0 limit.
- **Plotter:**
  - AMR vs h for φ = 0 and 90°;
  - number of maxima, positions, heights and p-t-p vs h;
  - harmonics $|A_2|\dots|A_8|$ vs c with $c^n$ guides;
  - a map of maxima vs (h, φ);
  - `job7_summary.csv`, which also gives the peaks with the Hall term removed.
- **Result (φ = 0):**
  - Maxima per 360°: 2 up to 11 T (a pure cos 2θ), 4 at 30 T, 6 at 40 T, 8 at 50 T, then 6–12.
  - The main peak stays at θ_exp ≈ 30–46° from 2 T to 180 T.
  - $|A_2|\propto c$ at small c. $|A_6|$ and $|A_8|$ rise roughly as $c^3$ and $c^4$, while $|A_4|$ rises more slowly than $c^2$ at the two smallest fields.
  - All harmonics saturate near c ≈ 0.5–1, which is the 40 T point.

## Investigation 8: construction, term by term (h = 40 T, χ = 100)
- **Runs (15 tasks):**
  - C1: Co layer only.
  - C2: + Ta A with $J_\text{CoTa}$. Variants: C2a without $J_\text{CoTa}$; C2B with Ta B instead of Ta A.
  - C3: both Ta layers, $t_\perp$ = V = 0.
  - C4: $t_\perp$ = 0.016 … 0.065, with V = 0.
  - C5: V = 0.0175 … 0.07, with $t_\perp$ = 0 and $\mu_\text{Co}$ compensated so the dressed Co level stays fixed.
  - C1 at $J_\text{Co}$ = 0.014 and 0.056.
  - Removed Ta layers are cut out of $H$ and the velocity matrices (on-site +50 eV, far from $E_F$).
- **Plotter:**
  - the ladder;
  - the V = 0 channel decomposition (σ(C3) = σ_Co + σ_TaA + σ_TaB exactly);
  - the $t_\perp$ and V scans against the full model (investigation 6);
  - the $J_\text{Co}$ panel;
  - `job8_summary.csv`.
- **Result (φ = 0 / 90°):**

| Step | p-t-p (%) | Main features at φ = 0 (θ_exp) | Correlation with full |
|---|---|---|---|
| C1 Co layer | 5.7 / 5.6 | maxima at 6° / 186°, as the analytic prediction (0°/90°); ≈ 0 at φ = 60° | 0.40 / 0.74 |
| C2a + Ta A, no $J_\text{CoTa}$ | 4.2 / 4.1 | – | 0.41 / 0.74 |
| C2 + Ta A with $J_\text{CoTa}$ (C2B identical) | 119 / 80 | main peak split into a doublet at 26° and 62° | 0.72 / 0.12 |
| C3 both layers | 128 / 85 | same as C2. Shares of $\sigma_{xx}$: Co 5 %, Ta A 47 %, Ta B 47 % | 0.72 / 0.12 |
| C4 + $t_\perp$ = 0.065 | 93 / 77 | doublet kept (26°, 58°), plus a 170° feature | 0.77 / 0.03 |
| C5 + V = 0.07 | 62 / 45 | **single main peak at 38°** and a ripple at 138° | **0.97 / 0.90** |
| full (investigation 6) | 97 / 44 | main peak at 42°, ripples at 138° and 170° | 1 / 1 |

  - $J_\text{Co}$ = 0.014 / 0.028 / 0.056 eV gives a Co-layer AMR of 0.8 / 5.7 / 11.5 %.

## Investigation 9: anatomy of the ripple bunch (ready to run)
- **Why:** at φ = 0 the AMR has one large peak per 180° and a bunch of three ripples, R1–R3, around θ_sim ≈ 45° (θ_exp ≈ 135°).
  - In the canonical data, the bunch is symmetric about θ_sim = 45° once the mirror-odd part is removed.
  - It needs Fourier harmonics up to m = 12 (canting order $c^6$).
  - It needs $V_\text{CoTa}$ and $t_\perp$, but not $J_\text{Co}$.
- **Runs** (investigation 6 model, χ = 100, 2° steps, all φ):
  - full model at 40 T (2° reference);
  - η = 0.010 and 0.020 eV at 50 T;
  - $t_\perp$ ∈ {0, 0.0325, 0.065} × V ∈ {0, 0.035, 0.07} at 50 T, with the dressed Co level fixed;
  - exchange projections: Ta z / Co z at 50 and 40 T, Ta z / Co full, Ta xy / Co full;
  - L = 36 (6048 states) at 40 and 50 T, in a separate sbatch with 10 CPUs and 8 workers.
- **Exact check built in:** with only $S_z$ in both exchanges, the AMR must repeat every 90°. This holds to 1e-12 in the L = 12 test.
- Every angle also stores `omega_T0`, the T = 0 grand potential, for a torque analogue $-\partial\Omega/\partial\theta$. It is reported for a single domain and for the average over the three $C_3$-related domains.
- **Plotter output:**
  - ripple anatomy: maxima, harmonic truncation, mirror split, spectrum;
  - robustness (η, L);
  - the $t_\perp$ × V grid;
  - the projections, with the size of their period-180° part;
  - torque;
  - `investigation9_summary.csv`.

## Investigation 10: the canting series (ready to run)
- **Runs:** investigation 6 model at χ = 100, h = 1, 4, 20, 25, 35, 45, 55, 60 T (c = 0.012 … 0.69), 2° steps.
- **Plotter:** combines these runs with investigations 6 and 7 to give:
  - $|A_{2n}|$(c) against $a_{2n}c^n$ from the small-c fit;
  - the coefficients $a_{2n}$ compared with the harmonics of the canted texture alone (geometry vs electrons);
  - the birth of each ripple: maxima vs c, and the harmonic order needed to reproduce them;
  - `investigation10_summary.csv` and `investigation10_coefficients.csv`.

## Investigation 11: $J_\text{Co}$ scan of the Fermi surface and the double vHs (ready to run; previewed at L = 30)
- **Why:** the ARPES team asks how the size of the Co exchange changes the Fermi surface and the double vHs of each
  texture. The reference figure `___paper_results/Summary_DoubleVHS_3Q_1Q_2Q_noVcota_20261201_003642.pdf` came from
  `KMKtag_AND_ARPES_hightenedkondo.py`, with older parameters ($J_\text{CoTa}$ = 10 $J_\text{Co}$) and badges set by hand.
- **Runs** (canonical investigation 6 model: $t_\perp$ = 0.065, V = 0.07, $\mu_\text{Co}$ = −0.0957 eV; $J_\text{CoTa}$ fixed at 0.28 eV;
  h = 0, so no canting and no Zeeman):
  - $J_\text{Co}/|t_\text{Co}|$ = 0, 1, 2, 4, 7, 10, 15 with $|t_\text{Co}|$ = 0.0434 eV (up to 0.651 eV), plus the canonical
    $J_\text{Co}$ = 0.028 eV (0.645 $|t_\text{Co}|$) as the reference: 8 tasks;
  - textures as in the reference script: 3Q (the broken tetrahedral 3Q of the transport runs), 1Q stripe $(0,0,(-1)^{m_1})$,
    2Q (120°) in-plane with angle $(2\pi/3)(2m_1+m_2)$; computed in parallel inside each task;
  - 400 × 400 Fermi-surface grid (full weight and Co rows only); the three $K_\text{co}$–$M_\text{co}$–$K'_\text{co}$ cuts on −1 … +1 eV
    in 2 meV steps, full weight and Co rows only; the Co filling.
  - About 1 GB per texture and 2–3 min per texture on one core at L = 30.
- **Plotter output** (`plots/`):
  - `Summary_DoubleVHS_3Q_1Q_2Q_<J>.pdf`: one per $J_\text{Co}$, in the layout of the reference, with computed badges;
  - `Inv11_FermiSurface_vs_Jco.pdf`, `Inv11_FermiSurface_Co_vs_Jco.pdf`: textures × $J_\text{Co}$;
  - `Inv11_cuts_vs_Jco_<texture>.pdf` (±0.3 eV) and `_wide.pdf` (±1 eV); `Inv11_EDC_at_M.pdf`;
  - `Inv11_doubleVHS_map.pdf`, `Inv11_gap_and_filling_vs_Jco.pdf`, `investigation11_doubleVHS.csv`.
- **Double-vHs criterion** (Co-projected cut, |E| ≤ 0.3 eV; details in the plotter docstring):
  - follow the brightest γ branch from $K_\text{co}$ and from $K'_\text{co}$ to $M_\text{co}$ by continuity in energy;
  - single vHs: the branch peaks at M (a dome);
  - double vHs: the branch dips at M (inverse Mexican hat), or is capped flat by a gap at M;
  - the badge also gives the distance from the branch at M to the next Co peak above it.
  - At the canonical $J_\text{Co}$ single domes have P = E(M) − E(flanks) = +12 … +14 meV and gapped cuts −2 … 0 meV.
- **Preview** (same code, L = 30, run in Claude's cloud workspace on 9 Dec 2026):
  - **Canonical $J_\text{Co}$:** 3Q 3/3, 1Q 2/3 (the 60° cut stays single), 2Q 0/3, as in investigations 2 and 6.
  - **$J_\text{Co}$ = 0:** a single dome on every cut of every texture. $J_\text{CoTa}$ alone does not gap the γ band.
  - **Up to 2 $|t_\text{Co}|$:** 3Q and 1Q keep the counting (3/3, 2/3). The splitting at M grows with $J_\text{Co}$:
    about 2 $J_\text{Co}$ for 1Q (58, 90, 178 meV) and 0.75–0.9 $J_\text{Co}$ for 3Q (24, 38, 66 meV).
    2Q stays single up to $|t_\text{Co}|$, then dips by 6–8 meV at M at 2 $|t_\text{Co}|$: the weak-coupling counting stops
    holding once $J_\text{Co}$ is comparable to the γ band's dispersion near $E_F$.
  - **From 4 $|t_\text{Co}|$ (0.17 eV):** the Co level is half filled ($n_\text{Co}$ = 0.25 at $J_\text{Co}$ = 0, 0.34 canonical, 0.54–0.69 at
    2 $|t_\text{Co}|$, 1.00 from 4 on). $E_F$ lies in the Co exchange gap, with the majority band near −$J_\text{Co}$ and the minority
    band near +$J_\text{Co}$. The γ pockets leave the Fermi surface; only the Ta pockets remain.
    At 4 and 7 the majority band is still inside −0.3 eV and dips at M for every texture, so the texture selectivity is lost
    (only the 1Q 60° cut stays a dome). From 10 on no Co band lies within ±0.3 eV.

## Investigation 12: the double-vHs splitting vs $J_\text{Co}$ and $t_\text{Co}$ (ready to run; previewed at L = 30)
- **Runs** (investigation 11 setup: canonical model, $J_\text{CoTa}$ = 0.28 eV, h = 0, textures 3Q / 1Q / 2Q (120°)):
  - $|t_\text{Co}|/t_1$ = 0.055, 0.060, 0.062 (canonical), 0.070, 0.075 × $J_\text{Co}/|t_\text{Co}|$ = 0, 1, 2 (J in units of the
    $t_\text{Co}$ of the same task): 15 tasks;
  - $\mu_\text{Co}$ follows $t_\text{Co}$ (default `INV12_MU=scaled`): $\mu_\text{Co}=2.545\,t_\text{Co}+\kappa V^2$, which is −0.0957 eV at the canonical
    $t_\text{Co}$ and keeps the bare γ band at the same filling ($n_\text{Co}$ = 0.25 at $J_\text{Co}$ = 0 for every $t_\text{Co}$).
    `INV12_MU=fixed` holds $\mu_\text{Co}$ = −0.0957 eV instead (separate results folder).
- **Part 2** (`investigation12_Jcanon.sbatch`, `INV12_SET=Jcanon`, 5 × 4 CPUs): the same five $t_\text{Co}$ at the canonical
  $J_\text{Co}$ = 0.028 eV, in the same folder name with the suffix `_Jcanon`. `investigation12_summaries.py` (run by the plot sbatch and by `investigation12_summaries.sbatch`)
  compiles `plots/Inv12_Summary_DoubleVHS_tCo_and_Jco_scans.pdf` next to the newest $t_\text{Co}$ results: part A, the $t_\text{Co}$
  scan at canonical $J_\text{Co}$ (default $|t_\text{Co}|/t_1$ = 0.04, 0.062, 0.08, 0.12, `--t-values`); part B, the $J_\text{Co}$ scan of
  investigation 11 at canonical $t_\text{Co}$ ($J_\text{Co}/|t_\text{Co}|$ ≤ 7, `--j-max`). Each part: an overview page (one narrow column
  per value) and one Summary_DoubleVHS page per value (3Q Fermi surface + 3 × 3 cuts with the Double / Single VHS badges),
  with sidebar bookmarks. Cut panels are narrow in k and tall in E, shown from −W to +0.05 eV (the lower γ branch;
  W = 0.08 eV at the canonical point, growing with $J_\text{Co} + |t_\text{Co}|$). `--metrics` adds a page of $t_\text{Co}$ metrics.
- **Part 3, wide $t_\text{Co}$ range** (`investigation12_Jcanon_wide.sbatch`, `INV12_SET=Jcanon INV12_T=wide`, 5 × 4 CPUs;
  `bash submit_pipeline.sh 12w` runs it and then `investigation12_summaries.sbatch`): $|t_\text{Co}|/t_1$ = 0.04, 0.062, 0.08,
  0.10, 0.12 at the canonical $J_\text{Co}$ ($J/|t|$ = 1.00 … 0.33), folder suffix `_Jcanon_twide`. The Summary PDF merges it with
  part 2 into one $t_\text{Co}$ scan of 9 values. `INV12_T=wide` also works for the $J_\text{Co}/|t_\text{Co}|$ grid (main sbatch,
  folder suffix `_twide`).
- **Plotter output** (`plots/`): `Inv12_cuts_grid_<texture>.pdf` ($t_\text{Co}$ × $J_\text{Co}$, 0° cut with the badge, narrow in k and tall in E),
  `Inv12_splitting_vs_J_and_tCo.pdf` (+ fit), `Inv12_vHs_shape_vs_J_and_tCo.pdf` (dip depth, position of the two maxima),
  `Inv12_band_vs_tCo.pdf`, `Inv12_doubleVHS_map.pdf`, `Inv12_FermiSurface_3Q.pdf`, `investigation12_splitting.csv`,
  `investigation12_fit.csv`, `investigation12_shape.csv`. The double-vHs criterion is investigation 11's (imported).
- **First-order picture** (degenerate perturbation theory at the three $M_\text{co}$ points, coupled by $M_a+Q_b=M_c$):
  - 3Q: $H_M=(J_\text{Co}/\sqrt3)\sum_j\sigma_j\otimes T_j$ has eigenvalues −J, 0, +J (two each): three levels $J_\text{Co}$ apart.
  - 1Q: $E_M\pm J_\text{Co}$ on the two cuts the stripe couples (splitting 2 $J_\text{Co}$); the third cut is untouched.
  - 120°: Q at K does not couple the M points, so no first-order splitting.
  - Check at the canonical point: bare dome top +26 meV, and the 3Q Co EDC at M has peaks at −2, 22, 54 meV ≈ 26 − 28, 26, 26 + 28.
- **Preview** (same code, L = 30, Claude's cloud workspace, 9 Dec 2026). Splitting at M in meV, 3Q / 1Q:

  | $\|t_\text{Co}\|/t_1$ | $\|t_\text{Co}\|$ (meV) | $J_\text{Co}=\|t_\text{Co}\|$ | $J_\text{Co}=2\|t_\text{Co}\|$ |
  |---|---|---|---|
  | 0.055 | 38.5 | 32 / 80 | 60 / 156 |
  | 0.060 | 42.0 | 36 / 88 | 64 / 171 |
  | 0.062 | 43.4 | 38 / 90 | 66 / 177 |
  | 0.070 | 49.0 | 44 / 100 | 74 / 200 |
  | 0.075 | 52.5 | 46 / 108 | 80 / 212 |

  - **The splitting is set by $J_\text{Co}$**, as the first-order picture says: 1Q = $J_\text{Co}$ (2.10 − 0.03 $J_\text{Co}/|t_\text{Co}|$),
    3Q = $J_\text{Co}$ (0.98 − 0.11 $J_\text{Co}/|t_\text{Co}|$), rms 0.8 meV over all 10 points each. $t_\text{Co}$ enters only through the
    small $J_\text{Co}/|t_\text{Co}|$ correction (3Q: 0.87 $J_\text{Co}$ at $J_\text{Co}=|t_\text{Co}|$, 0.76 $J_\text{Co}$ at 2 $|t_\text{Co}|$).
  - **The shape is set by $J_\text{Co}/|t_\text{Co}|$:** the two vHs maxima sit 40 % (3Q) / 35–39 % (1Q) of the way from M to K at
    $J_\text{Co}=|t_\text{Co}|$ and 60 % / 60–63 % at 2 $|t_\text{Co}|$, for every $t_\text{Co}$. The dip at M is 0.14–0.18 $|t_\text{Co}|$ (3Q) and
    0.08–0.10 $|t_\text{Co}|$ (1Q) at $J_\text{Co}=|t_\text{Co}|$, 0.38–0.42 and 0.25–0.29 $|t_\text{Co}|$ at 2 $|t_\text{Co}|$.
  - **$t_\text{Co}$ alone** ($J_\text{Co}$ = 0) scales the dome: the K → M rise is ≈ $|t_\text{Co}|$ (38 → 52 meV) and the top sits at ≈ 0.57 $|t_\text{Co}|$.
  - **Counting:** 3Q 3/3 and 1Q 2/3 at every $t_\text{Co}$ and $J_\text{Co}$ > 0; 120° 0/3 at $J_\text{Co}=|t_\text{Co}|$ and 3/3 at 2 $|t_\text{Co}|$
    (as in investigation 11) for every $t_\text{Co}$.
  - With $\mu_\text{Co}$ scaled, the whole Co block scales with $|t_\text{Co}|$ at fixed $J_\text{Co}/|t_\text{Co}|$; the near-perfect collapse shows that
    $V_\text{CoTa}$ and the Ta bands do not break that scaling noticeably.

