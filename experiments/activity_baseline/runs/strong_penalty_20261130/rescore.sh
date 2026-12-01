#!/bin/bash
# Re-score trained strong-penalty fits with the centered conditional Wald (training was fine).
cd /n/scratch/users/y/yuz087/projects/SB200_Final
P=$HOME/python_env/grn/bin/python; RD=experiments/activity_baseline/runs/strong_penalty_20261130
work() { export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1; shift
  for ap in "$@"; do d=$RD/ap_$ap
    [[ -e $d/wald.pt ]] && mv $d/wald.pt $d/wald_uncentered_failed.pt
    { $P experiments/activity_matrix/conditional_wald.py $d/model.pt --out $d/wald.pt --center-activity --device cuda &&
      $P experiments/activity_matrix/edge_evaluation.py $d/model.pt --part validation --wald $d/wald.pt > $d/validation.json &&
      $P experiments/activity_baseline/diagnose.py $d/model.pt > $d/diagnose.json; } > $d/rescore.log 2>&1 && echo "done $ap" || echo "FAILED $ap"
  done; }
work 0 0.3 3 100 & work 1 1 10 & wait; echo finished
