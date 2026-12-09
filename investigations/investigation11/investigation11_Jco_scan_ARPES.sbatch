#!/bin/bash

##################################################################################################
### INVESTIGATION 11 (ARPES): J_Co scan of the Fermi surface and of the double vHs
###        canonical model (t_perp 0.065, V_CoTa 0.07, mu_Co -0.0957, J_CoTa 0.28 fixed), zero field;
###        J_Co / |t_Co| = 0, 1, 2, 4, 7, 10, 15 (tasks 1-7) + canonical J_Co = 0.028 eV (task 8);
###        each task: textures 3Q, 1Q, 2Q (120 deg) in parallel
### Total Cluster Usage: 8 tasks * 4 CPUs = 32 CPUs (<= 300 CPUs)
### Memory: 3 workers x ~1 GB (measured at L=30, 400 x 400 grid) = ~3 GB of the 16 GB requested
### Run time: ~2-3 min per texture on one core at L=30
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-01:00:00
#SBATCH --job-name=Inv11_Jco_ARPES
#SBATCH --array=1-8
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation11_Jco_scan_ARPES-%A_%a.out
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

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation11/investigation11_Jco_scan_ARPES.py
