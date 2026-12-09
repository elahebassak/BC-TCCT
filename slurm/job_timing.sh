#!/bin/bash
#SBATCH --job-name=tb-timing
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=logs/timing_%j.out
# Same-device latency: every decoder on the GPU, then every decoder on the CPU (1 thread and 8 threads).
cd "$SLURM_SUBMIT_DIR"
source slurm/config.sh
module load $MODULES
source "$ENVDIR/bin/activate"
python time_decoders.py --device cuda --batches 1 2048 --out results/timing
python time_decoders.py --device cpu --threads 1 --batches 1 256 --out results/timing
python time_decoders.py --device cpu --threads 8 --batches 1 256 --out results/timing
