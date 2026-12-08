#!/bin/bash

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-00:30:00
#SBATCH --job-name=Plot_Inv3_hz
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation3_plot-%J.out
#SBATCH --gpus=0

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# Memory: same figure types as plot_job2_ARPES (peaks above 6 GB); 32 GB leaves ample headroom
#SBATCH --mem=32G
#SBATCH --mail-user=amsalda@post.bgu.ac.il
#SBATCH --mail-type=END
#SBATCH --chdir=/home/amsalda/Co3rd_Ta_S2

echo `date`
echo -e "\nSLURM_JOBID:\t\t" $SLURM_JOBID
echo -e "SLURM_JOB_NODELIST:\t" $SLURM_JOB_NODELIST "\n\n"

export MPLBACKEND=Agg

module load anaconda
source activate my_env

/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation3/investigation3_plot.py
