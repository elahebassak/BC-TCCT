#!/bin/bash
# Submit one group of experiments:
#   bash slurm/submit.sh classical      exact ML + WAVA for the five codes          (5 GPU jobs, <= 8 h each)
#   bash slurm/submit.sh timing         same-device latency                         (1 GPU job, < 1 h)
#   bash slurm/submit.sh A              unshared-weight decoder, five codes         (5 training jobs)
#   bash slurm/submit.sh B              BC-TCCT, three seeds, five codes            (15 training jobs)
#   bash slurm/submit.sh C              component ablation                          (15 training jobs)
#   bash slurm/submit.sh D              exactly equivariant variant, five codes     (5 training jobs)
#   bash slurm/submit.sh E              ablation chain on (2,1,3), (2,1,7) and more (9 training jobs)
#   bash slurm/submit.sh min            smallest set covering A, B and D (11 training jobs)
# Optional second argument: an array range, e.g.  bash slurm/submit.sh B 0-5
set -e
cd "$(dirname "$0")/.."
source slurm/config.sh
if [[ "$ACCOUNT" == *CHANGEME* ]]; then
  echo "Set ACCOUNT in slurm/config.sh first. Accounts available to you:"; sshare -U -u "$USER" -n -P -o Account 2>/dev/null | sort -u
  exit 1
fi
mkdir -p logs results runs
case "$1" in
  classical)
    sbatch --account="$ACCOUNT" --gpus="$GPU" --time=08:00:00 --array="${2:-0-4}" slurm/job_classical.sh ;;
  timing)
    sbatch --account="$ACCOUNT" --gpus="$GPU" --time=01:30:00 slurm/job_timing.sh ;;
  A|B|C|D|E|min)
    CFG="configs/tier_$1.txt"
    N=$(grep -v '^\s*#' "$CFG" | sed '/^\s*$/d' | wc -l)
    sbatch --account="$ACCOUNT" --gpus="$GPU" --time="$TRAIN_TIME" --array="${2:-0-$((N-1))}" \
           --export=ALL,CFG="$CFG",EPOCHS="$EPOCHS" slurm/job_train.sh
    echo "submitted $CFG ($N configurations, $EPOCHS epochs each)" ;;
  *)
    sed -n '2,12p' "$0"; exit 1 ;;
esac
