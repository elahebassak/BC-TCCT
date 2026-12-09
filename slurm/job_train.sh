#!/bin/bash
#SBATCH --job-name=bctcct
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/train_%A_%a.out
# One training run per array task.  Line (SLURM_ARRAY_TASK_ID + 1) of the file $CFG holds the arguments
# of train.py.  If the time budget is reached, the task resubmits itself and resumes from its checkpoint.
cd "$SLURM_SUBMIT_DIR"
source slurm/config.sh
module load $MODULES
source "$ENVDIR/bin/activate"
LINE=$(grep -v '^\s*#' "$CFG" | sed '/^\s*$/d' | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
echo "config: $LINE   epochs: $EPOCHS   host: $(hostname)   gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
eval python train.py $LINE --epochs $EPOCHS --time-budget-min $TRAIN_BUDGET_MIN
RC=$?
if [ $RC -eq 3 ]; then
  echo "not finished: resubmitting array task $SLURM_ARRAY_TASK_ID"
  sbatch --account="$ACCOUNT" --gpus="$GPU" --time="$TRAIN_TIME" --array="$SLURM_ARRAY_TASK_ID" \
         --export=ALL,CFG="$CFG",EPOCHS="$EPOCHS" slurm/job_train.sh
fi
exit 0
