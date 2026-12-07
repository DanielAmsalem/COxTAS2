#!/bin/bash

##################################################################################################
### JOB 6 (ARPES part): V_CoTa scan at a FIXED DRESSED Co LEVEL (mu_Co re-tuned per V, co_level.py),
###        vector spin-ARPES + Co-only A_Co(k, E_F); same 6 V values as the AMR part
###        snapshots per V: h = 0 (compare with ARPES at E_F) + 40 T at 0 / 42 / 130 deg
### Total Cluster Usage: 6 tasks * 5 CPUs = 30 CPUs (<= 300 CPUs)
### Memory: 4 workers x 0.9 GB (measured at L=30) = ~4 GB of the 32 GB requested per task
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-03:00:00
#SBATCH --job-name=Job6_dCo_ARPES
#SBATCH --array=1-6
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/job6_dressedCo_ARPES-%A_%a.out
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

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/job6_dressedCo_ARPES.py
