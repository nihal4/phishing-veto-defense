cd v2 && export HSPLIT=v2
../../.venv/bin/python -u ../cost_curve.py > cost.log 2>&1 && echo "cost done" || echo "cost FAILED"
../../.venv/bin/python -u ../xgb_secondary.py > xgb.log 2>&1 && echo "xgb done" || echo "xgb FAILED"
