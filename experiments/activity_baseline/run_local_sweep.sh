#!/bin/bash
# Run the 40-fit activity-baseline sweep on GPUs of an existing allocation.
# Usage (from anywhere): bash experiments/activity_baseline/run_local_sweep.sh RUN_DIR [GPU_IDS]
#   GPU_IDS defaults to "0 1". One worker per GPU, each with one CPU thread.
# Rerunning with the same RUN_DIR skips tasks that already have validation.json;
# an incomplete task's files are moved to task_<id>/failed_<time>/ and it is refitted.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
run_dir="${1:?usage: run_local_sweep.sh RUN_DIR [GPU_IDS]}"
read -r -a gpu_ids <<< "${2:-0 1}"
n_gpus=${#gpu_ids[@]}
python_bin="${PYTHON_BIN:-$HOME/python_env/grn/bin/python}"
[[ -x "$python_bin" ]] || { echo "Python not found: $python_bin" >&2; exit 1; }
mkdir -p "$run_dir"

activity_penalties=(0 0.001 0.01 0.1)
# One no-direction-prior control, then three margins by three strengths.
margins=(0 0 0 0 0.005 0.005 0.005 0.02 0.02 0.02)
prior_fractions=(0 1e-6 1e-4 1e-2 1e-6 1e-4 1e-2 1e-6 1e-4 1e-2)

run_worker() {
    local worker_id="$1" gpu_id="$2" task_id task_dir ap m f
    export CUDA_VISIBLE_DEVICES="$gpu_id" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for (( task_id=worker_id; task_id<40; task_id+=n_gpus )); do
        ap="${activity_penalties[task_id / 10]}"
        m="${margins[task_id % 10]}"
        f="${prior_fractions[task_id % 10]}"
        task_dir="$run_dir/task_$task_id"
        if [[ -s "$task_dir/validation.json" ]]; then
            echo "$(date +%T) skip task $task_id (done)"; continue
        fi
        if [[ -e "$task_dir/model.pt" || -e "$task_dir/train.log" ]]; then
            local old="$task_dir/failed_$(date +%Y%m%d_%H%M%S)"
            mkdir -p "$old"; mv "$task_dir"/model.pt "$task_dir"/train.log "$task_dir"/validation.json "$old"/ 2>/dev/null
        fi
        mkdir -p "$task_dir"
        echo "$(date +%T) start task $task_id GPU $gpu_id ap=$ap margin=$m fraction=$f"
        if {
            echo "activity_penalty=$ap margin=$m prior_fraction=$f gpu=$gpu_id"
            "$python_bin" -u experiments/activity_baseline/train.py \
                --model tf_only --activity-mode kd_zero --size-factor total \
                --edge-split split --split-seed 42 \
                --margin "$m" --prior-fraction "$f" \
                --activity-penalty "$ap" --steps 10000 \
                --device cuda --out "$task_dir/model.pt" &&
            "$python_bin" experiments/activity_matrix/edge_evaluation.py \
                "$task_dir/model.pt" --part validation > "$task_dir/validation.json.tmp" &&
            mv "$task_dir/validation.json.tmp" "$task_dir/validation.json"
        } > "$task_dir/train.log" 2>&1; then
            echo "$(date +%T) done task $task_id"
        else
            echo "$(date +%T) FAILED task $task_id; see $task_dir/train.log" >&2
        fi
    done
}

echo "$(date) host $(hostname) GPUs ${gpu_ids[*]} -> $run_dir"
pids=()
for (( w=0; w<n_gpus; w++ )); do
    run_worker "$w" "${gpu_ids[w]}" > "$run_dir/worker_$w.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
done_count=$(ls "$run_dir"/task_*/validation.json 2>/dev/null | wc -l)
echo "$(date) finished: $done_count/40 tasks have validation.json"
