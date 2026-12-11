"""Seed list and validation/test row indices (into the public CSVs) for every dataset; run from code/v3 with HSPLIT=v2."""
import numpy as np
import pandas as pd

rows = []
for name in ("uci", "ucidedup", "hannousse-age+rank"):
    for seed in range(20):
        run = np.load(f"runs/{name}_{seed}.npz")
        for part, key in (("validation", "va"), ("test", "te")):
            rows.append(dict(data=name, seed=seed, part=part, rows=" ".join(map(str, np.sort(run[key])))))
pd.DataFrame(rows).to_csv("results_splits.csv", index=False)
print(len(rows), "splits written")
