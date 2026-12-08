#!/bin/bash

##################################################################################################
### INVESTIGATION 9 (finite-size check): the full model at L = 36 (6048 states), h = 40 and 50 T, chi = 100, 4-degree steps
### Peak CPU Usage: 2 tasks * 10 CPUs = 20 CPUs (runs alongside the main part, 292 CPUs together)
### Memory: one L = 36 worker needs ~2.1x an L = 30 worker (~5 GB); 8 workers = ~40 GB of the 60 GB requested
### Wall time: each angle costs ~3x an L = 30 angle (6048^3 vs 4200^3); 45 angles / 8 workers
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=1-00:00:00
#SBATCH --job-name=Inv9_L36
#SBATCH --array=1-2
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation9_ripples_AMR_L36-%A_%a.out
#SBATCH --gpus=0

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --mail-user=amsalda@post.bgu.ac.il
#SBATCH --mail-type=END
#SBATCH --chdir=/home/amsalda/Co3rd_Ta_S2

echo `date`
echo -e "\nSLURM_ARRAY_JOB_ID:\t" $SLURM_ARRAY_JOB_ID
echo -e "SLURM_ARRAY_TASK_ID:\t" $SLURM_ARRAY_TASK_ID
echo -e "SLURM_JOB_NODELIST:\t" $SLURM_JOB_NODELIST "\n\n"

mkdir -p /home/amsalda/Co3rd_Ta_S2/jobs

export COXTAS_L=36
export INV9_SET=L36
export INV_THETAS_HALF=45
module load anaconda
source activate my_env

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation9/investigation9_ripples_AMR.py
