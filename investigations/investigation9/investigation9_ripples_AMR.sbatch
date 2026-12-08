#!/bin/bash

##################################################################################################
### INVESTIGATION 9: anatomy of the zfAMR ripples (investigation 6 model, chi = 100, 2-degree theta steps)
###   1 full_h40 | 2-3 eta 0.010 / 0.020 at 50 T | 4-12 t_perp {0, 0.0325, 0.065} x V {0, 0.035, 0.07} at 50 T
###   (dressed Co level fixed) | 13-16 exchange projections (Ta z / Co z at 50 and 40 T, Ta z / Co full, Ta xy / Co full)
### Peak CPU Usage: 16 tasks * 17 CPUs = 272 CPUs; with the L = 36 part (2 x 10 CPUs) 292 CPUs (<= 300)
### Memory: 15 workers x 2.4 GB (measured at L=30) = ~36 GB of the 60 GB requested per task
### Wall time: 90 angles per task, about twice an investigation 8 task
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-12:00:00
#SBATCH --job-name=Inv9_ripples
#SBATCH --array=1-16
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation9_ripples_AMR-%A_%a.out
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

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation9/investigation9_ripples_AMR.py
