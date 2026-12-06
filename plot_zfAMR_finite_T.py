# -*- coding: utf-8 -*-
import os
import json
import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

# --- Parse SLURM Environment Variables ---
job_name = os.environ.get('SLURM_JOB_NAME', 'zfAMR_each')
pattern = r"zfAMR(_each)?"
match = re.search(pattern, job_name)

if match:
    each_flag = bool(match.group(1))  # evaluates to True if '_each' is matched
    print(f"Parsed successfully: each = {each_flag}")
else:
    print(f"Job name '{job_name}' did not match pattern. Using defaults.")
    each_flag = True

L = 30
alpha = 0.1
spin_noise_scale = 0
W = 2.0

# --- Locate the Target Directory ---
# Matches exactly with the new main.py output directory format
output_dir = Path(f"JointModel_Transport_wolffMCMC_alpha0.1_noise0.0_W2.0")

if not output_dir.exists():
    raise FileNotFoundError(f"Directory {output_dir} does not exist. Did the simulation finish?")

# Fetch all result JSON files (ignoring .lock files)
json_files = list(output_dir.glob("results_*.json"))
if not json_files:
    raise FileNotFoundError(f"No valid JSON results files found in {output_dir}.")

print(f"Found {len(json_files)} data chunks/paths. Aggregating histories...")

# --- Extract, Aggregate, and Average Data ---
theta_to_rhos = defaultdict(list)
T_vals = None

for json_path in json_files:
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Grab the temperature schedule once (it's identical across all files)
    if T_vals is None:
        T_vals = np.array(data["T_meas_schedule"])
        
    for res in data["results"]:
        # Round theta slightly to avoid float precision mismatch when grouping keys
        th_deg = round(res["theta_deg"], 4) 
        theta_to_rhos[th_deg].append(res["rho_xx"])

# Now compute the mean across all collected paths for each theta
thetas_deg = []
rho_matrix = []

# Sort strictly by theta to ensure plot lines are ordered sequentially
for th in sorted(theta_to_rhos.keys()):
    thetas_deg.append(th)
    
    # Stack all paths for this theta and calculate the mean history
    rho_stacked = np.array(theta_to_rhos[th])
    rho_mean = np.mean(rho_stacked, axis=0)
    rho_matrix.append(rho_mean)

thetas_deg = np.array(thetas_deg)
rho_matrix = np.array(rho_matrix)  # Shape will be (N_theta, N_T)

# --- Calculate Zero-Field AMR ---
# Average resistivity across all measured angles at each temperature
rho_avg = np.mean(rho_matrix, axis=0) 

# zfAMR = (rho(theta) - rho_avg) / rho_avg  (represented as a percentage)
amr_matrix = ((rho_matrix - rho_avg) / rho_avg) * 100.0

# =============================================================================
# PLOT 1: AMR vs Theta (Based on "each" boolean)
# =============================================================================
# Pick a few representative temperatures to plot
target_Ts = [4.0, 15.0, 27.0, 35.0, 50.0]
colors = ['navy', 'blue', 'dodgerblue', 'forestgreen', 'firebrick']

if each_flag:
    # Produce a separate graph for each selected temperature
    for target_T, color in zip(target_Ts, colors):
        plt.figure(figsize=(10, 6))
        
        t_idx = np.abs(T_vals - target_T).argmin()
        actual_T = T_vals[t_idx]
        
        if actual_T <= 26.0:
            phase = "3Q"
        elif actual_T <= 37.0:
            phase = "1Q"
        else:
            phase = "2Q"
            
        plt.plot(thetas_deg, amr_matrix[:, t_idx], marker='o', markersize=6, linewidth=2, color=color,
                 label=f"T = {actual_T:.1f} K [{phase}]")

        plt.title(f"Zero-Field AMR vs. In-Plane Angle $\\theta$ at T={actual_T:.1f}K\n$\\alpha={alpha}$, Noise={spin_noise_scale}, Paths={len(json_files)}", fontsize=14)
        plt.xlabel("Magnetic Domain Angle $\\theta$ (Degrees)", fontsize=12)
        plt.ylabel(r"zfAMR (%) $\left[ \frac{\rho_{xx}(\theta) - \rho_{avg}}{\rho_{avg}} \right]$", fontsize=12)
        plt.xticks(np.arange(0, 361, 45))
        plt.axhline(0, color='black', linewidth=1, linestyle='--')
        plt.grid(True, linestyle=':', alpha=0.7)
        plt.legend(loc='best', fontsize=10)
        plt.tight_layout()

        line_plot_path = output_dir / f"zfAMR_vs_Theta_T{actual_T:.1f}K.png"
        plt.savefig(line_plot_path, dpi=300)
        plt.close()
        print(f"-> Saved {line_plot_path.name}")
        
else:
    # Plot all temperatures collectively on a single graph
    plt.figure(figsize=(10, 6))
    
    for target_T, color in zip(target_Ts, colors):
        t_idx = np.abs(T_vals - target_T).argmin()
        actual_T = T_vals[t_idx]
        
        if actual_T <= 26.0:
            phase = "3Q"
        elif actual_T <= 37.0:
            phase = "1Q"
        else:
            phase = "2Q"
            
        plt.plot(thetas_deg, amr_matrix[:, t_idx], marker='o', markersize=6, linewidth=2, color=color,
                 label=f"T = {actual_T:.1f} K [{phase}]")

    plt.title(f"Zero-Field AMR vs. In-Plane Angle $\\theta$\n$\\alpha={alpha}$, Noise={spin_noise_scale}, Paths={len(json_files)}", fontsize=14)
    plt.xlabel("Magnetic Domain Angle $\\theta$ (Degrees)", fontsize=12)
    plt.ylabel(r"zfAMR (%) $\left[ \frac{\rho_{xx}(\theta) - \rho_{avg}}{\rho_{avg}} \right]$", fontsize=12)
    plt.xticks(np.arange(0, 361, 45))
    plt.axhline(0, color='black', linewidth=1, linestyle='--')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='best', fontsize=10)
    plt.tight_layout()

    line_plot_path = output_dir / f"zfAMR_vs_Theta_lines.png"
    plt.savefig(line_plot_path, dpi=300)
    plt.close()
    print(f"-> Saved {line_plot_path.name}")

# =============================================================================
# PLOT 2: Rho_xx vs Temperature for all Thetas
# =============================================================================
plt.figure(figsize=(12, 7))

for i, theta in enumerate(thetas_deg):
    plt.plot(T_vals, rho_matrix[i, :], marker='o', markersize=3, 
             label=f"$\\theta$ = {theta:.0f}$^\\circ$")

plt.title(f"Zero-Field Thermal Resistivity Memory (Averaged over {len(json_files)} Paths)\n$\\alpha={alpha}$ eV/K, Noise={spin_noise_scale}", fontsize=14)
plt.xlabel("Temperature (K)", fontsize=12)
plt.ylabel(r"$\rho_{xx}$ ($h/e^2$)", fontsize=12)

# Highlight Phase Boundaries
plt.axvspan(4.0, 26.0, color='blue', alpha=0.1, label='3Q Tetrahedral (Background)')
plt.axvspan(26.0, 37.0, color='green', alpha=0.1, label='1Q Stripes (Background)')
plt.axvspan(37.0, 100.0, color='red', alpha=0.1, label='2Q Coplanar 120 (Background)')

plt.grid(True, linestyle=':', alpha=0.7)

# Move legend outside the plot since numerous thetas will clutter the data
plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left", fontsize='x-small', ncol=2)
plt.tight_layout()

rho_plot_path = output_dir / f"rho_xx_vs_T_all_thetas.png"
plt.savefig(rho_plot_path, dpi=300)
plt.close()

print(f"-> Saved {rho_plot_path.name}")
print("Data analysis complete.")