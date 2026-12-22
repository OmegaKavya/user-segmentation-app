"""Check the browser implementation against the Python reference.

Runs the reference on the two bundled datasets and one wider generated one with
the page's own settings,
writes the results to a temporary directory and has the Node scripts compare
the JavaScript against them. Needs numpy and node; run from anywhere:

    python scripts/verify_parity.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))

from methods import by_algorithm, gap_statistic, stability  # noqa: E402
from validity import Mulberry32, assess  # noqa: E402

# The settings in web/src/worker.js and web/src/components/Lab.jsx.
KS = list(range(2, 9))
REPEATS = 30
GAP_DRAWS = 10
STABILITY_DRAWS = 6
HEAVY_LIMIT = 500
GAP_LIMIT = 1000


def subsample(X, limit, seed=42):
    """The same rows worker.js takes."""
    if len(X) <= limit:
        return X
    return X[np.sort(Mulberry32(seed).permutation(np.arange(len(X)))[:limit])]


def wide():
    """Three groups in 100 columns. The browser code abandons a distance or a
    mixture component once it can no longer win, which only happens when there
    are more columns than the bundled datasets have."""
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 3, (3, 100))
    return (centres[np.arange(600) % 3] + rng.normal(0, 1, (600, 100))).round(4)


def main():
    with open(os.path.join(ROOT, "web", "src", "datasets.json")) as handle:
        datasets = json.load(handle)
    datasets["wide"] = {"X": wide().tolist()}

    cluster, methods = {}, {}
    for name, data in datasets.items():
        X = np.array(data["X"], dtype=float)
        print(f"reference: {name}, {len(X)} rows", flush=True)
        cluster[name] = {"X": data["X"], "expected": assess(X, ks=KS, repeats=REPEATS)}
        S = subsample(X, HEAVY_LIMIT)
        G = subsample(X, GAP_LIMIT)
        methods[name] = {
            "X": S.tolist(),
            "gapX": G.tolist(),
            "ks": KS,
            "gapDraws": GAP_DRAWS,
            "stabilityDraws": STABILITY_DRAWS,
            "gap": gap_statistic(G, KS, 42, draws=GAP_DRAWS),
            "stability": {a: stability(S, KS, 42, a, draws=STABILITY_DRAWS)
                          for a in ("kmeans", "gmm", "ward")},
            "byAlgorithm": by_algorithm(S, KS, 42),
        }

    failed = False
    with tempfile.TemporaryDirectory() as folder:
        for script, fixture in (("verify_cluster.mjs", cluster), ("verify_methods.mjs", methods)):
            path = os.path.join(folder, script.replace(".mjs", ".json"))
            with open(path, "w") as handle:
                json.dump(fixture, handle)
            run = subprocess.run(["node", os.path.join(ROOT, "scripts", script), path])
            failed = failed or run.returncode != 0
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
