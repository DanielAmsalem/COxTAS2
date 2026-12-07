#!/bin/bash

##################################################################################################
### JOB 6 (AMR part): V_CoTa scan at a FIXED DRESSED Co LEVEL (mu_Co re-tuned per V, co_level.py),
###        T=0 zfAMR at h = 40 T, chi = 100; 6 values: V_CoTa / t1 = 0, 0.05, 0.075, 0.10, 0.125, 0.15
### Peak CPU Usage: 6 tasks * 17 CPUs = 102 CPUs; with the ARPES part (30 CPUs) 132 CPUs (<= 300)
### Memory: 15 workers x 2.4 GB (measured at L=30) = ~36 GB of the 60 GB requested per task
### Time: as Job 5 plus the mu_Co calibration (up to ~12 single-threaded h = 0 diagonalizations)
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-08:00:00
#SBATCH --job-name=Job6_dCo_AMR
#SBATCH --array=1-6
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/job6_dressedCo_AMR-%A_%a.out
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

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/job6_dressedCo_AMR.py
