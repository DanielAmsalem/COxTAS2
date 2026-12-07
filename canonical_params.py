# -*- coding: utf-8 -*-
"""
Single source of truth for the canonical COxTAS2 model parameters that are not ablated.

Imported by Jobs 1-4, the zero-field ARPES script (KMKtag_AND_ARPES_hightenedkondo.py),
main.py, chi_sweep.py and their plotters. Job 5 scans V_CoTa explicitly and uses T_PERP only.

  T_PERP : bare Ta-Ta interlayer hopping [eV]. 0.065 eV is the pristine 2H-TaS2 value
           (Luo et al., Nano Lett. 26, 1011 (2026)); the measured 150 meV in Co0.33TaS2 is a
           kz = 0, Co-dressed value and is handled by the kz-resolved scan (Job 4).
  V_COTA : Co-Ta hybridization [eV]. Needed for the zfAMR to match experiment; the exact value
           is chosen from Job 5 (V_CoTa scan of ARPES + AMR). PROVISIONAL default 0.07 eV
           (= 0.1 t1, the value of the original zfAMR fits). After Job 5, set V_COTA_DEFAULT
           here, or override for one submission with the environment variable V_COTA, e.g.
               V_COTA=0.0525 bash submit_pipeline.sh 1 2 3 4
           (sbatch exports the submitting shell's environment to the jobs).
  TAG    : suffix used in every output-folder name, so runs with different values never mix.
"""
import os

T_PERP = 0.065
V_COTA_DEFAULT = 0.07
V_COTA = float(os.environ.get("V_COTA", V_COTA_DEFAULT))
TAG = f"tperp{T_PERP:g}_V{V_COTA:g}"
