#!/bin/bash

##################################################################################################
### INVESTIGATION 12 (ARPES): double-vHs splitting as a function of both J_Co and t_Co
###        canonical model (t_perp 0.065, V_CoTa 0.07, J_CoTa 0.28 fixed), zero field;
###        part 3 (INV12_SET=Jcanon, INV12_T=wide): |t_Co|/t1 = 0.04, 0.062 (canonical), 0.08, 0.10, 0.12 at the
###        canonical J_Co = 0.028 eV (5 tasks), for the Summary_DoubleVHS pages of investigation12_summaries.py;
###        mu_Co = 2.545 t_Co + kappa V^2 (INV12_MU=scaled, default) or -0.0957 eV (INV12_MU=fixed);
###        each task: textures 3Q, 1Q, 2Q (120 deg) in parallel
### Total Cluster Usage: 5 tasks * 4 CPUs = 20 CPUs (<= 300 CPUs)
### Memory: 3 workers x ~1 GB (measured at L=30, 400 x 400 grid) = ~3 GB of the 16 GB requested
### Run time: ~2-3 min per texture on one core at L=30
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-01:00:00
#SBATCH --job-name=Inv12_Jcanon_wide
#SBATCH --array=1-5
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation12_Jcanon_wide-%A_%a.out
#SBATCH --gpus=0

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --mail-user=amsalda@post.bgu.ac.il
#SBATCH --mail-type=END
#SBATCH --chdir=/home/amsalda/Co3rd_Ta_S2

echo `date`
echo -e "\nSLURM_ARRAY_JOB_ID:\t" $SLURM_ARRAY_JOB_ID
echo -e "SLURM_ARRAY_TASK_ID:\t" $SLURM_ARRAY_TASK_ID
echo -e "SLURM_JOB_NODELIST:\t" $SLURM_JOB_NODELIST "\n\n"

mkdir -p /home/amsalda/Co3rd_Ta_S2/jobs

module load anaconda
source activate my_env

export INV12_SET=Jcanon INV12_T=wide
/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation12/investigation12_tCo_Jco_scan_ARPES.py
