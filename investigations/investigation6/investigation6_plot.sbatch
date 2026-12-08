#!/bin/bash

#SBATCH --partition=cpu
#SBATCH --qos=ymeir
#SBATCH --constraint=cpu256
#SBATCH --time=0-00:30:00
#SBATCH --job-name=Plot_Inv6
#SBATCH --output=/home/amsalda/Co3rd_Ta_S2/jobs/investigation6_plot-%J.out
#SBATCH --gpus=0

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# Memory: 2 ARPES npz files (300 x 300 maps + cuts) and 84 small JSON files; 16 GB leaves ample headroom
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

# Optional experimental overlay. Keep the experimental files OUTSIDE the repository, e.g.:
#   EXP_ARGS="--exp-phi0 /home/amsalda/exp_data/zfAMR_deviceA.csv --exp-phi90 /home/amsalda/exp_data/zfAMR_deviceB.csv"
# (two columns: angle in deg, resistance; add --theta-offset <deg> if the frame differs from -90)
EXP_ARGS=""

for SNAP in h0_ref h40_th130; do
    /home/amsalda/.conda/envs/my_env/bin/python /home/amsalda/Co3rd_Ta_S2/investigations/investigation6/investigation6_plot.py --snapshot $SNAP $EXP_ARGS
done
