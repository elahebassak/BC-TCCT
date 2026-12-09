#!/bin/bash
# One-time environment setup on the cluster (run on a login node):   bash slurm/setup_env.sh
set -e
cd "$(dirname "$0")/.."
source slurm/config.sh
module load $MODULES
if [ ! -d "$ENVDIR" ]; then
  virtualenv --no-download "$ENVDIR"
fi
source "$ENVDIR/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index torch numpy
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__)"
mkdir -p logs results runs
echo "Environment ready. Quick self-tests (about one minute on the login node):"
python codes.py
python tests/test_model.py
echo "Setup finished."
