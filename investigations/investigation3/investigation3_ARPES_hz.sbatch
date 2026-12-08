#!/bin/bash

##################################################################################################
### INVESTIGATION 3: Finite Out-of-Plane Field (h_z) Vector Spin-ARPES Across All 9 Ablations (canonical t_perp)
### Total Cluster Usage: 9 array tasks * 5 CPUs = 45 CPUs (<= 300 CPUs), ~3-4 min wall time
### Memory: 4 workers x 0.9 GB (measured at L=30) = ~4 GB of the 32 GB requested per task
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-02:00:00
#SBATCH --job-name=Inv3_ARPES_hz
#SBATCH --array=1-9
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation3_ARPES_hz-%A_%a.out
#SBATCH --gpus=0

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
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

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation3/investigation3_ARPES_hz.py
