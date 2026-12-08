#!/bin/bash

##################################################################################################
### INVESTIGATION 7: number of zfAMR peaks vs preparation field. The Job 6 model (mu_Co = -0.0957 eV) at chi = 100,
###        h = 0, 2, 11, 30, 40, 50, 70, 100, 130, 180, 230, 300 T (canting c = chi h g mu_B = 0 ... 3.47)
### Peak CPU Usage: 12 tasks * 17 CPUs = 204 CPUs (<= 300)
### Memory: 15 workers x 2.4 GB (measured at L=30) = ~36 GB of the 60 GB requested per task
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-06:00:00
#SBATCH --job-name=Inv7_hscan
#SBATCH --array=1-12
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation7_hscan_AMR-%A_%a.out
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

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation7/investigation7_hscan_AMR.py
