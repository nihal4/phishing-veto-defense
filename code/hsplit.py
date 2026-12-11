"""
Hannousse domain groups and 20-fold assignment, shared by run_np, joint_np and r2_common.
Default: the original splits (last two host labels, sklearn's fold order).
HSPLIT=v2: registrable domain under the pinned Public Suffix List, and the fold order permuted per seed, because
StratifiedGroupKFold puts the largest groups in the same fold index whatever the seed.
"""
import os
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

V2 = os.environ.get("HSPLIT") == "v2"
PSL = Path(__file__).resolve().parent.parent / "data_external/psl/public_suffix_list.dat"


def private_suffixes():
    text = PSL.read_text(encoding="utf-8").split("// ===BEGIN PRIVATE DOMAINS===")
    parse = lambda block: {l.strip() for l in block.splitlines() if l.strip() and not l.startswith("//")}
    return parse(text[0]), parse(text[1].split("// ===END PRIVATE DOMAINS===")[0])


def public_suffix(host, rules):
    parts = host.split(".")
    for i in range(len(parts)):  # longest match first
        tail = ".".join(parts[i:])
        if "!" + tail in rules:
            return ".".join(parts[i + 1:])
        if tail in rules or "*." + ".".join(parts[i + 1:]) in rules:
            return tail
    return parts[-1]


def registrable(host, rules):
    suf = public_suffix(host, rules)
    head = host[: -len(suf)].rstrip(".")
    return f"{head.split('.')[-1]}.{suf}" if head else host


def domain_of(urls):
    if not V2:
        return urls.map(lambda u: ".".join((urlsplit(u).hostname or u).split(".")[-2:]))
    icann, private = private_suffixes()
    rules = icann | private
    return urls.map(lambda u: registrable((urlsplit(u).hostname or u).lower().rstrip("."), rules))


def folds(X, y, groups, seed):
    f = [te for _, te in StratifiedGroupKFold(20, shuffle=True, random_state=seed).split(X, y, groups)]
    return [f[i] for i in np.random.RandomState(3000 + seed).permutation(20)] if V2 else f


YEARS = os.environ.get("HAGE") == "years"


def coarsen(names, A):
    """HAGE=years: the two columns counted from the crawl date, in whole years (negative codes kept). See EXPERIMENTS.md R9."""
    if not YEARS:
        return A
    A = np.array(A, float)
    for c in ("domain_age", "domain_registration_length"):
        j = names.index(c)
        A[:, j] = np.where(A[:, j] < 0, A[:, j], np.floor(A[:, j] / 365))
    return A
