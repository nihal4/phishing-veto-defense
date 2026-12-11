# Round 4 queue (EXPERIMENTS.md). Run from code/:  nohup sh run_v2.sh > v2/queue.log 2>&1 &
export HSPLIT=v2
PY="$PWD/../.venv/bin/python -u"
C="$PWD"
stage() {  # stage NAME SCRIPT ARGS...; stops the queue on the first failure
    name=$1; script=$2; shift 2
    echo "$(date '+%H:%M') start $name"
    $PY "$C/$script" "$@" > "$name.log" 2>&1 || { echo "$(date '+%H:%M') FAILED $name"; exit 1; }
    echo "$(date '+%H:%M') done $name"
}
cd "$C/v2"
SEEDS=$(seq 0 19)
stage run_np run_np.py run $SEEDS
stage run_np_report run_np.py report
stage joint joint_np.py
stage cfr cfr.py run $SEEDS
stage cfr_report cfr.py report
# the mimicry model reuses the same run_np outputs
cd "$C/v2m"
mkdir -p runs && ln -sf "$C"/v2/runs/uci*.npz "$C"/v2/runs/hannousse*.npz runs/
cp ../v2/results_np.csv ../v2/results_joint.csv .
export CFR_COPIES=10
stage mimic cfr.py run $SEEDS
stage mimic_report cfr.py report
unset CFR_COPIES
cd "$C/v2"
stage r3 r3_reanalysis.py
stage donors r3_donors.py
stage e1 e1_random.py
stage e7 e7_budget.py
stage e9 e9_realizable.py
stage ceil5 ceiling_recall.py 5
stage ceil10 ceiling_recall.py 10
stage ceil7 ceiling_recall.py 7
stage e6a e6_faked.py $(seq 0 9) --per-size 1 --out results_e6_a.csv
stage e6b e6_faked.py $(seq 10 19) --per-size 1 --out results_e6_b.csv
stage e6 summarise_e6.py
stage xai xai.py run $SEEDS
stage xai_report xai.py report
echo "$(date '+%H:%M') queue complete"
