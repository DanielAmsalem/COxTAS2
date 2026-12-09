#!/bin/bash

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-00:30:00
#SBATCH --job-name=Inv12_Summaries
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation12_summaries-%J.out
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
# Summary_DoubleVHS pages: t_Co scans at canonical J_Co (narrow _Jcanon and wide _Jcanon_twide, merged) + the J_Co scan
# of investigation 11; writes <..._Jcanon>/plots/Inv12_Summary_DoubleVHS_tCo_and_Jco_scans.pdf
/home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation12/investigation12_summaries.py
