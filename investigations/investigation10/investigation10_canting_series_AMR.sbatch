#!/bin/bash

##################################################################################################
### INVESTIGATION 10: the canting series (investigation 6 model, chi = 100, all phi, 2-degree theta steps)
###   h = 1, 4, 20, 25, 35, 45, 55, 60 T (c = 0.012 ... 0.69); combined with investigations 6 and 7 in the plotter
### Peak CPU Usage: 8 tasks * 17 CPUs = 136 CPUs (<= 300)
### Memory: 15 workers x 2.4 GB (measured at L=30) = ~36 GB of the 60 GB requested per task
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-12:00:00
#SBATCH --job-name=Inv10_series
#SBATCH --array=1-8
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation10_canting_series_AMR-%A_%a.out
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

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation10/investigation10_canting_series_AMR.py
