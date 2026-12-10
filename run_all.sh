#!/usr/bin/env bash
# Run the full pipeline from inside code/:  cd code && bash ../run_all.sh
# Slow stages (query attacks) take 10-25 min each; run them in the background if you like.
set -euo pipefail

python3 train_baseline.py          | tee train_baseline.log
python3 attack_surrogate.py        | tee attack_surrogate.log
python3 attack_blackbox_query.py   | tee attack_blackbox.log
python3 gnn_defense.py             | tee gnn_defense.log
python3 gnn_gated_defense.py       | tee gnn_gated.log
python3 defense_robust.py          | tee defense.log            # ~30 min
python3 defense_ecosystem_gate.py  | tee defense_ecosystem.log  # ~15 min
python3 defense_hard_gate.py       | tee defense_gate.log       # ~25 min
python3 final_experiment.py hard   | tee final_experiment_hard.log
python3 -I phase2_check.py         | tee phase2_check.log
python3 -I hannousse_longtail.py   | tee hannousse_longtail.log
python3 final_hannousse.py         | tee final_hannousse.log
python3 hard_ceiling.py            | tee hard_ceiling.log
python3 final_experiment.py        | tee final_experiment.log   # ~4 min, independent of the stages above
python3 fragility.py               | tee fragility.log          # ~15 min, veto dependence on immutable features
