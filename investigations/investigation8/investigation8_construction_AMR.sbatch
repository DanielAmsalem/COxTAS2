#!/bin/bash

##################################################################################################
### INVESTIGATION 8: construction instead of ablation at h = 40 T, chi = 100: Co layer -> + Ta A -> + Ta B ->
###        + t_perp (0 -> 0.065) or + V_CoTa (0 -> 0.07, dressed Co level fixed); J_Co variants of the Co layer
### Peak CPU Usage: 15 tasks * 17 CPUs = 255 CPUs (<= 300)
### Memory: 15 workers x 2.4 GB (measured at L=30) = ~36 GB of the 60 GB requested per task
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-06:00:00
#SBATCH --job-name=Inv8_constr
#SBATCH --array=1-15
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation8_construction_AMR-%A_%a.out
#SBATCH --gpus=0

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=17
#SBATCH --mem=60G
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

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation8/investigation8_construction_AMR.py
