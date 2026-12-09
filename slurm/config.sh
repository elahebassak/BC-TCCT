# ---------------------------------------------------------------------------------------------
# Edit these values once.  Everything else reads them from here.
# ---------------------------------------------------------------------------------------------
# Your Slurm account (run:  sshare -U -u $USER   to list the accounts you can charge, e.g. def-xxxx)
ACCOUNT="${ACCOUNT:-def-CHANGEME}"

# GPU request.  On Rorqual a full H100 is "h100:1".  If your allocation prefers a GPU slice, replace it by
# the slice name shown on the Rorqual page of the Alliance documentation.
GPU="${GPU:-h100:1}"

# Python environment created by slurm/setup_env.sh
ENVDIR="${ENVDIR:-$HOME/envs/bctcct}"
MODULES="StdEnv/2023 python/3.11"

# Training length.  1000 is the protocol of the paper.  Use the SAME value for every run you compare.
EPOCHS="${EPOCHS:-1000}"

# Wall-clock limit of one training job, and the budget (minutes) after which train.py stops cleanly and
# the job resubmits itself to continue from its checkpoint.
TRAIN_TIME="${TRAIN_TIME:-23:59:00}"
TRAIN_BUDGET_MIN="${TRAIN_BUDGET_MIN:-1380}"
