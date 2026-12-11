"""R7 scale mapping (EXPERIMENTS.md): service May-2020 rank for a sample of Hannousse domains. python3 -I r7_map.py"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from final_hannousse import DATA
from hsplit import private_suffixes, registrable
from r7_ordinary import HEAD, OUT, ROOT

key = (ROOT / "data_external/openpagerank.key").read_text().strip()
icann, private = private_suffixes()
rules = icann | private
d = pd.read_csv(DATA)
d["dom"] = d.url.map(lambda u: registrable((urlsplit(u).hostname or "").lower().rstrip("."), rules))
d = d[d.dom.str.contains(r"[a-z]", regex=True)]
g = d.groupby("dom").page_rank.median()
g = g[g == g.round()].astype(int)
rng = np.random.RandomState(5)
pick = []
for level in sorted(g.unique()):
    names = np.array(sorted(g[g == level].index))
    pick += list(rng.choice(names, min(60, len(names)), replace=False))
out = []
for i in range(0, len(pick), 100):
    body = json.dumps({"domains": pick[i:i + 100], "include_history": True}).encode()
    req = urllib.request.Request("https://openpagerank.keywordseverywhere.com/v1/domains/bulk", data=body,
                                 headers=dict(HEAD, Authorization="Bearer " + key, **{"Content-Type": "application/json"}))
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            out.append(json.loads(r.read()))
    except urllib.error.HTTPError as e:
        print(e.code, e.read()[:300].decode(errors="replace"))
        sys.exit(1)
    (OUT / "ranks_map.json").write_text(json.dumps({"picked": {k: int(g[k]) for k in pick}, "pages": out}))
    print(min(i + 100, len(pick)), "of", len(pick), flush=True)
print("done")
