#!/bin/bash

##################################################################################################
### INVESTIGATION 6 (AMR part): canonical model with the dressed-level mu_Co = -0.0957 eV (canonical_params.py,
###        MU_CO_DRESSED) instead of 2.545 t_Co; Job 1's six 'full' points h = 11, 40 T x chi = 1, 10, 100
### Peak CPU Usage: 6 tasks * 17 CPUs = 102 CPUs; with the ARPES part (5 CPUs) 107 CPUs (<= 300)
### Memory: 15 workers x 2.4 GB (measured at L=30) = ~36 GB of the 60 GB requested per task
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-06:00:00
#SBATCH --job-name=Inv6_dCo_AMR
#SBATCH --array=1-6
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation6_dressedCo_AMR-%A_%a.out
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

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation6/investigation6_dressedCo_AMR.py
