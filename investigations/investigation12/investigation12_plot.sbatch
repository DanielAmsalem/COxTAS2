#!/bin/bash

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-00:30:00
#SBATCH --job-name=Plot_Inv12
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation12_plot-%J.out
#SBATCH --gpus=0

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# Memory: 45 ARPES npz files (~12 MB each: 400 x 400 maps + cuts); 16 GB leaves ample headroom
#SBATCH --mem=16G
#SBATCH --mail-user=amsalda@post.bgu.ac.il
#SBATCH --mail-type=END
#SBATCH --chdir=/home/amsalda/Co3rd_Ta_S2

echo `date`
echo -e "\nSLURM_JOBID:\t\t" $SLURM_JOBID
echo -e "SLURM_JOB_NODELIST:\t" $SLURM_JOB_NODELIST "\n\n"

export MPLBACKEND=Agg

module load anaconda
source activate my_env

# INV12_MU (scaled / fixed) is inherited from the submitting shell, as for the compute job
/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation12/investigation12_plot.py
# Summary_DoubleVHS pages: t_Co scan at canonical J_Co (part 2 of this investigation) + J_Co scan of investigation 11
/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation12/investigation12_summaries.py
