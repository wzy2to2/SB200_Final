#!/bin/bash
# Stronger activity penalties for the TF-only kd_zero activity baseline, no G prior.
# lambda_a ~= 0.0235 / sigma^2 (prior SD of delta): 0.3->0.28, 1->0.15, 3->0.09, 10->0.05, 100->0.015.
# Usage (from anywhere): bash experiments/activity_baseline/run_strong_penalty.sh RUN_DIR [GPU_IDS]
# Rerunning with the same RUN_DIR skips tasks that already have diagnose.json.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
run_dir="${1:?usage: run_strong_penalty.sh RUN_DIR [GPU_IDS]}"
read -r -a gpu_ids <<< "${2:-0 1}"
n_gpus=${#gpu_ids[@]}
python_bin="${PYTHON_BIN:-$HOME/python_env/grn/bin/python}"
mkdir -p "$run_dir"
penalties=(0.3 1 3 10 100)

run_worker() {
    local worker_id="$1" gpu_id="$2" i ap task_dir
    export CUDA_VISIBLE_DEVICES="$gpu_id" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for (( i=worker_id; i<${#penalties[@]}; i+=n_gpus )); do
        ap="${penalties[i]}"
        task_dir="$run_dir/ap_$ap"
        if [[ -s "$task_dir/diagnose.json" ]]; then echo "$(date +%T) skip ap=$ap"; continue; fi
        if [[ -e "$task_dir" ]]; then mv "$task_dir" "${task_dir}_failed_$(date +%H%M%S)"; fi
        mkdir -p "$task_dir"
        echo "$(date +%T) start ap=$ap GPU $gpu_id"
        if {
            "$python_bin" -u experiments/activity_baseline/train.py \
                --model tf_only --activity-mode kd_zero --size-factor total \
                --edge-split split --split-seed 42 --margin 0 --prior-fraction 0 \
                --activity-penalty "$ap" --steps 10000 --device cuda --out "$task_dir/model.pt" &&
            "$python_bin" experiments/activity_matrix/conditional_wald.py \
                "$task_dir/model.pt" --out "$task_dir/wald.pt" --center-activity --device cuda &&
            "$python_bin" experiments/activity_matrix/edge_evaluation.py \
                "$task_dir/model.pt" --part validation --wald "$task_dir/wald.pt" > "$task_dir/validation.json" &&
            "$python_bin" experiments/activity_baseline/diagnose.py "$task_dir/model.pt" > "$task_dir/diagnose.json"
        } > "$task_dir/train.log" 2>&1; then
            echo "$(date +%T) done ap=$ap"
        else
            echo "$(date +%T) FAILED ap=$ap; see $task_dir/train.log" >&2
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
echo "$(date) finished"
