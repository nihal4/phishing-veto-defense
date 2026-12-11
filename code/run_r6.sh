# R6 after the cost curve and XGBoost. Run from code/:  nohup sh run_r6.sh > v2/r6_wait.log 2>&1 &
while pgrep -f 'sh run_cost_xgb.sh' >/dev/null; do sleep 60; done
cd v2 && export HSPLIT=v2 PYTHONPATH=..
../../.venv/bin/python -u ../r6_rows.py > r6_rows.log 2>&1 && echo "rows done" || echo "rows FAILED"
../../.venv/bin/python -u ../r6_gwo.py > r6_gwo.log 2>&1 && echo "gwo done" || echo "gwo FAILED"
