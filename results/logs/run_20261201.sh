#!/bin/bash
# Final total-count fits of the activity / G-prior options with the best settings found in experiments/.
cd "$(dirname "$0")/../.."
PY=${PYTHON_BIN:-$HOME/python_env/grn/bin/python}
run() {  # gpu name train-args...
    local gpu=$1 name=$2; shift 2
    CUDA_VISIBLE_DEVICES=$gpu $PY src/train.py "$@" --size_factor total --out results/$name.pt > results/logs/$name.log 2>&1 &&
    CUDA_VISIBLE_DEVICES=$gpu $PY src/uncertainty.py results/$name.pt >> results/logs/$name.log 2>&1 &&
    echo "$(date +%T) done $name" || echo "$(date +%T) FAILED $name"
}
( run 0 grn_tf_only_total_gprior --model tf_only --g_prior split --margin 0 --prior_fraction 0.01 --steps2 20000
  run 0 grn_free_total_gprior --model tf_only --activity free --g_prior split --margin 0 --prior_fraction 0.01 --steps2 10000 --patience 200 ) &
( run 1 grn_baseline_ap100_total --model tf_only --activity baseline --activity_penalty 100 --steps2 10000 --patience 200
  run 1 grn_kd_zero_total_gprior --model tf_only --activity kd_zero --g_prior split --margin 0 --prior_fraction 1e-4 --steps2 10000 --patience 200 ) &
wait
