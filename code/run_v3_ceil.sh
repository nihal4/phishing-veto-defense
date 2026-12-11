# after run_v3.sh: leak-free ceiling. Run from code/:  nohup sh run_v3_ceil.sh > v3/ceil_wait.log 2>&1 &
until grep -qE 'queue complete|FAILED' v3/queue.log; do sleep 60; done
grep -q 'queue complete' v3/queue.log || { echo "queue failed"; exit 1; }
cd v3 && HSPLIT=v2 HAGE=years PYTHONPATH=.. ../../.venv/bin/python -u ../ceiling_recall.py > ceil.log 2>&1 && echo "ceil done" || echo "ceil FAILED"
