cd v2 && export HSPLIT=v2
../../.venv/bin/python -u ../xai.py run 14 15 16 17 18 19 > xai_rest.log 2>&1 && ../../.venv/bin/python -u ../xai.py report > xai_report.log 2>&1 && echo "xai done" || { echo "xai FAILED"; exit 1; }
../../.venv/bin/python -u ../cost_curve.py > cost.log 2>&1 && echo "cost done" || echo "cost FAILED"
