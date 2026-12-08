# -*- coding: utf-8 -*-
"""
Single source of truth for the canonical COxTAS2 model parameters that are not ablated.

Imported by Jobs 1-6, the zero-field ARPES script (KMKtag_AND_ARPES_hightenedkondo.py),
main.py, chi_sweep.py and their plotters. Job 5 scans V_CoTa explicitly; Job 6 uses MU_CO_DRESSED.
The current results (folders *_tperp0.065_V0.07, job4_tperp_scan_results_V0.07,
job5_Vscan_*_results_tperp0.065, zfAMR_FC_results/theta_correct_no_sat_under90) were produced with
these values and the Co parameters in each script's BASE_PARAMS (t_Co = -0.062 t1, J_Co = 0.04 t1,
mu_Co = 2.545 t_Co, J_CoTa = 0.28 eV; Luo et al., Nat. Commun. 17, 3610 (2026), Eq. (1), in units
of t1).

  T_PERP : bare Ta-Ta interlayer hopping [eV]. 0.065 eV is the pristine 2H-TaS2 value
           (Luo et al., Nano Lett. 26, 1011 (2026)); the measured 150 meV in Co0.33TaS2 is a
           kz = 0, Co-dressed value and is handled by the kz-resolved scan (Job 4).
  V_COTA : Co-Ta hybridization [eV]. Needed for the zfAMR to match experiment (V = 0 does not).
           CANONICAL 0.07 eV (= 0.1 t1), chosen 2026-12-07 after Job 5. Override for one submission
           with the environment variable V_COTA, e.g.
               V_COTA=0.0525 bash submit_pipeline.sh 1 2 3 4
           (sbatch exports the submitting shell's environment to the jobs).
  MU_CO_DRESSED : mu_Co for Job 6 only [eV] (Jobs 1-5 keep mu_Co = 2.545 t_Co = -0.1105 eV).
           V_CoTa = 0.07 pushes the Co level up by ~12-16 meV (level repulsion from the Ta band) and
           empties the gamma pockets (0.34 -> 0.13 e per Co at h = 0). -0.0957 eV (= 2.205 t_Co) restores
           the V = 0 Co filling (0.337 e per Co; L = 30, pristine broken 3Q, h = 0) and with it the
           circles in the Star-of-David triangles. Found by bisection on the Co filling (investigation6_co_level.py).
  TAG    : suffix used in every output-folder name, so runs with different values never mix.
"""
import os

T_PERP = 0.065
V_COTA_DEFAULT = 0.07
V_COTA = float(os.environ.get("V_COTA", V_COTA_DEFAULT))
TAG = f"tperp{T_PERP:g}_V{V_COTA:g}"

MU_CO_DRESSED = -0.0957             # Job 6 only; see docstring
