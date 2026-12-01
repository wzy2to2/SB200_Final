#!/bin/bash
#SBATCH --job-name=grn-baseline
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-activity-baseline-%j.out
#SBATCH --error=slurm-activity-baseline-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
if [[ ! -f experiments/activity_baseline/train.py ]]; then
    echo 'Submit this job from the SB200_Final repository root.' >&2
    exit 1
fi

python_bin="${PYTHON_BIN:-$HOME/python_env/grn/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    exit 1
fi

run_dir="experiments/activity_baseline/runs/job_${SLURM_JOB_ID:?}"
mkdir -p experiments/activity_baseline/runs
mkdir "$run_dir"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "Job: $SLURM_JOB_ID; host: $(hostname); output: $run_dir"
"$python_bin" -u experiments/activity_baseline/train.py \
    --model tf_only \
    --activity-mode kd_zero \
    --size-factor total \
    --edge-split split \
    --split-seed 42 \
    --margin 0.005 \
    --prior-fraction 1e-6 \
    --activity-penalty 0.01 \
    --steps 10000 \
    --device cuda \
    --out "$run_dir/model.pt" \
    "$@"
