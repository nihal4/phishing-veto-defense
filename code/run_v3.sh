# R9 leak-free rerun (EXPERIMENTS.md). Run from code/:  nohup sh run_v3.sh > v3/queue.log 2>&1 &
export HSPLIT=v2 HAGE=years
PY="$PWD/../.venv/bin/python -u"
C="$PWD"
stage() { name=$1; script=$2; shift 2
    echo "$(date '+%H:%M') start $name"
    $PY "$C/$script" "$@" > "$name.log" 2>&1 || { echo "$(date '+%H:%M') FAILED $name"; exit 1; }
    echo "$(date '+%H:%M') done $name"; }
cd "$C/v3"
SEEDS=$(seq 0 19)
stage run_np run_np.py run $SEEDS
stage run_np_report run_np.py report
stage joint joint_np.py
stage cfr cfr.py run $SEEDS
stage cfr_report cfr.py report
stage r3 r3_reanalysis.py
cd "$C/v3m"
mkdir -p runs && ln -sf "$C"/v3/runs/uci*.npz "$C"/v3/runs/hannousse*.npz runs/
cp ../v3/results_np.csv ../v3/results_joint.csv .
export CFR_COPIES=10
stage mimic cfr.py run $SEEDS
stage mimic_report cfr.py report
echo "$(date '+%H:%M') queue complete"
