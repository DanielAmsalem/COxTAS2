#!/bin/bash

##################################################################################################
### INVESTIGATION 4: t_perp scan of the canonical model (V_CoTa = 0.07) at h = 40 T, chi = 100
###        11 values = 5 Gauss-Legendre kz nodes for t_perp(kz=0) = 0.15 + {0, .03, .065, .08, .12, .15}
### Peak CPU Usage: 11 tasks * 17 CPUs = 187 CPUs (<= 300 CPUs). Submit AFTER investigation 1 has finished
### (investigation 1 alone uses 238 CPUs); submit_pipeline.sh chains it.  Wall time per task ~ one investigation 1 task.
### Memory: 15 workers x 2.4 GB (measured at L=30) = ~36 GB of the 60 GB requested per task
##################################################################################################

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-06:00:00
#SBATCH --job-name=Inv4_tperp
#SBATCH --array=1-11
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation4_tperp_scan-%A_%a.out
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

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation4/investigation4_tperp_scan.py
