"""How far do the sampled tests differ from the same tests on every row?

Above 2,000 rows the permutation test runs on a sample, above 1,000 the gap
statistic does, and above 500 the other two do. This prints both answers for the two bundled datasets and for three
generated sets of 10,000 rows. The figures the page quotes come from here.
Takes several minutes; needs numpy, scikit-learn and node:

    python scripts/compare_sampled.py
"""
import json
import os
import subprocess
import tempfile

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def generated():
    sets = {}
    for name, spread in (("groups", 2.6), ("faint", 7.0)):
        X, _ = make_blobs(n_samples=10000, n_features=8, centers=3,
                          cluster_std=spread, random_state=0)
        sets[name] = X
    sets["noise"] = np.random.default_rng(0).random((10000, 8))
    return {name: StandardScaler().fit_transform(X).round(4).tolist()
            for name, X in sets.items()}


def main():
    with open(os.path.join(ROOT, "web", "src", "datasets.json")) as handle:
        sets = {name: data["X"] for name, data in json.load(handle).items()}
    sets.update(generated())
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "sets.json")
        with open(path, "w") as handle:
            json.dump(sets, handle)
        subprocess.run(["node", os.path.join(ROOT, "scripts", "compare_sampled.mjs"), path],
                       check=True)


if __name__ == "__main__":
    main()
