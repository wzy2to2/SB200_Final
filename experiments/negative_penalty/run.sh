#!/bin/bash
# Negative-penalty comparison: scalar TF-only activity, total-count size factors, 20,000 steps.
# See README.md in this folder and docs/negative_penalty_report.md.
#
#   base          no prior, no penalty
#   gprior        signed G prior on the split's prior edges (m = 0, f = 0.01)
#   gprior_neg_F  G prior + l1 on G over unannotated pairs (held-out negatives exempt), --off_fraction F
#   l1_F          l1 on every entry of G, no G prior, --off_fraction F
#   gprior_negW_L G prior + l1 on W = a G over unannotated pairs (held-out negatives exempt), --off_lambda L
#   l1W_L         l1 on every entry of W = a G (a plain lasso), no G prior, --off_lambda L
#   gprior_l1W_L  G prior + l1 on every entry of W = a G, --off_lambda L
#   (for l1 on W, W_jg is pulled to 0 roughly when L > |W_jg| / SE_jg^2 of the base fit;
#    L = 3 / 10 / 30 / 100 zero about 50 / 80 / 95 / 99% of the pairs)
#
# Finished fits (a *_wald.pt exists) are skipped, so the script can be rerun to add settings.
# Usage, from anywhere:  bash experiments/negative_penalty/run.sh
cd "$(dirname "$0")/../.."
PY=${PYTHON_BIN:-$HOME/python_env/grn/bin/python}
OUT=experiments/negative_penalty/runs/negpen_20261201
mkdir -p $OUT/logs
COMMON="--model tf_only --size_factor total --steps2 20000 --patience 100"
PRIOR="--g_prior split --margin 0 --prior_fraction 0.01"
run() {  # name train-args...
    local name=$1; shift
    if [ -f $OUT/${name}_wald.pt ]; then echo "$(date +%T) skip $name"; return; fi
    $PY src/train.py $COMMON "$@" --out $OUT/$name.pt > $OUT/logs/$name.log 2>&1 &&
    $PY src/uncertainty.py $OUT/$name.pt >> $OUT/logs/$name.log 2>&1 &&
    echo "$(date +%T) done $name" || echo "$(date +%T) FAILED $name"
}
run base
run gprior $PRIOR
for F in 1e-3 1e-2 1e-1 1; do
    run gprior_neg_$F $PRIOR --off_fraction $F --off_scope negatives
    run l1_$F --off_fraction $F --off_scope all
done
for L in 3 10 30 100; do
    run gprior_negW_$L $PRIOR --off_target W --off_lambda $L --off_scope negatives
    run l1W_$L --off_target W --off_lambda $L --off_scope all
done
for L in 3 5 10 30; do
    run gprior_l1W_$L $PRIOR --off_target W --off_lambda $L --off_scope all
done

# score (|W|, |G|, |z|; full, holdout, validation and the *_np scopes), results table, diagnostics
$PY src/evaluate_edges.py $(ls $OUT/*.pt | grep -v _wald.pt) --out $OUT/edge_metrics.csv > $OUT/evaluate.log 2>&1
$PY experiments/negative_penalty/summarize.py $OUT
$PY experiments/negative_penalty/diagnose.py $OUT
echo "$(date +%T) all done"
