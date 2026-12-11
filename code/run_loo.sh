# R4-A, after the Round 4 queue (EXPERIMENTS.md). Run from code/:  nohup sh run_loo.sh > v2/loo_wait.log 2>&1 &
until grep -qE 'queue complete|FAILED' v2/queue.log; do sleep 60; done
grep -q 'queue complete' v2/queue.log || { echo "queue failed, not running"; exit 1; }
cd v2 && HSPLIT=v2 ../../.venv/bin/python -u ../loo_veto.py > loo.log 2>&1 && echo "loo done" || echo "loo FAILED"
