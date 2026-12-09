#!/bin/bash
#SBATCH --job-name=tb-classical
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/classical_%A_%a.out
# Exact ML and WAVA(1/2/4) for one code per array task (0..4), 4/5/6 dB, on the GPU.
cd "$SLURM_SUBMIT_DIR"
source slurm/config.sh
module load $MODULES
source "$ENVDIR/bin/activate"
CODES=("(2,1,3)" "(2,1,4)" "(3,2,3)" "(2,1,7)" "(3,1,7)")
python classical.py --code "${CODES[$SLURM_ARRAY_TASK_ID]}" --ebn0 4 5 6 --decoders ML WAVA1 WAVA2 WAVA4 \
       --min-fe 100 --max-frames 5e9 --time-limit-min ${CLASSICAL_MIN_PER_SNR:-150} --out results/classical
