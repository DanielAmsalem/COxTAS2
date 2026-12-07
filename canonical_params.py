# -*- coding: utf-8 -*-
"""
Single source of truth for the canonical COxTAS2 model parameters that are not ablated.

Imported by Jobs 1-6, the zero-field ARPES script (KMKtag_AND_ARPES_hightenedkondo.py), main.py,
chi_sweep.py and their plotters.

  T_PERP : bare Ta-Ta interlayer hopping [eV]. 0.065 eV is the pristine 2H-TaS2 value
           (Luo et al., Nano Lett. 26, 1011 (2026)); the measured 150 meV in Co0.33TaS2 is a
           kz = 0, Co-dressed value and is handled by the kz-resolved scan (Job 4).
  V_COTA : Co-Ta hybridization [eV]. Needed for the zfAMR to match experiment. PROVISIONAL default
           0.07 eV (= 0.1 t1) until Job 6 (V_CoTa scan at a fixed dressed Co level) fixes it.
           Override for one submission with the environment variable V_COTA (sbatch exports the
           submitting shell's environment to the jobs); MU_CO must then be given as well.

  Co gamma band (changed 2026-12-07). The Co-only 3Q fit of
     H.-L. Luo et al., "Discovery of van Hove singularities: electronic fingerprints of 3Q magnetic
     order in a van der Waals quantum magnet", Nat. Commun. 17, 3610 (2026), Eq. (1), in eV:
     t = -0.062, J = 0.04, mu = 2.545 t  (mu = 2t, J = 0 without 3Q order).
  T_CO, J_CO : those values, literally. Code before 2026-12-07 multiplied them by t1 = 0.7
           (t_Co = -0.0434, J_Co = 0.028). With the literal values the paper's model reproduces the
           measured gamma_K band bottom (-34.5 meV vs about -35 meV, their Fig. 2e).
  MU_CO_PAPER : 2.545 * T_CO, the paper's level. Their model has no Ta, so this is a DRESSED level.
  MU_CO  : bare Co level of the joint model. V_CoTa pushes the Co level up by ~kappa * V^2 (level
           repulsion from the mostly filled Ta band), so mu_Co is re-tuned until the gamma band
           keeps the paper's filling (0.34 e per Co at h = 0, broken 3Q); see co_level.py / Job 6.
           MU_CO_DEFAULT is that value at V_COTA_DEFAULT, computed off-cluster at L = 30:
           -0.14309 eV = 2.308 t_Co at V = 0.07 (gamma_K = -32.5 meV, gamma_M = -6.5 meV;
           measured about -35 and -23 meV; the paper's own model also places gamma_M too high,
           their Supplementary Fig. S16). Set it from Job 6 together with V_COTA_DEFAULT.
           Override with the environment variable MU_CO (e.g. MU_CO=-0.124 for mu = 2t).
  J_COTA : Co-moment -> Ta-electron exchange, 0.28 eV, the zfAMR engine. Kept fixed when J_Co
           changed (it was 10 x 0.028 eV, i.e. 10 x the old scaled J_Co).
  J_COTA_UNIT : 0.028 eV, the unit of the J_mult loops in main.py / chi_sweep.py (J_mult = 10
           gives J_COTA), kept so those scripts reproduce the same exchange as before.
  TAG, CO_TAG : suffixes used in output-folder names, so runs with different values never mix.
"""
import os

T_PERP = 0.065

V_COTA_DEFAULT = 0.07
V_COTA = float(os.environ.get("V_COTA", V_COTA_DEFAULT))

T_CO = -0.062
J_CO = 0.04
MU_CO_PAPER = 2.545 * T_CO          # -0.15779 eV

MU_CO_DEFAULT = -0.14309            # dressed-level calibration at V_COTA_DEFAULT (see docstring)
if os.environ.get("MU_CO"):
    MU_CO = float(os.environ["MU_CO"])
elif abs(V_COTA - V_COTA_DEFAULT) < 1e-12:
    MU_CO = MU_CO_DEFAULT
elif V_COTA == 0.0:
    MU_CO = MU_CO_PAPER
else:
    raise RuntimeError(
        f"V_COTA={V_COTA} differs from V_COTA_DEFAULT={V_COTA_DEFAULT}: mu_Co depends on V, so set MU_CO "
        "as well (its Job 6 calibrated value, e.g. from job6_Vscan_summary.csv).")

J_COTA_UNIT = 0.028
J_COTA = 10.0 * J_COTA_UNIT         # 0.280 eV

CO_TAG = f"tCo{abs(T_CO):g}_muCo{abs(MU_CO):.4f}"
TAG = f"tperp{T_PERP:g}_V{V_COTA:g}_{CO_TAG}"
