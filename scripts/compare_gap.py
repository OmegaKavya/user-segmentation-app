"""How often does the gap statistic's sample choose the same k as every row?

One comparison on a handful of sets says little about a choice this sensitive,
so this runs it over 22 generated sets of 10,000 rows. The count the page
quotes comes from here. Needs numpy, scikit-learn and node:

    python scripts/compare_gap.py
"""
import json
import os
import subprocess
import tempfile

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = 10000


def generated():
    """Three and five groups at several spreads, noise, and one correlated cloud."""
    for centres, spread, seeds in ((3, 1.5, 3), (3, 2.6, 6), (3, 4.0, 3), (5, 2.6, 4)):
        for seed in range(seeds):
            X, _ = make_blobs(n_samples=ROWS, n_features=8, centers=centres,
                              cluster_std=spread, random_state=seed)
            yield f"{centres}groups_std{spread}_{seed}", X
    for seed in range(3):
        rng = np.random.default_rng(seed)
        yield f"noise_{seed}", rng.random((ROWS, 8))
        yield f"cloud_{seed}", rng.multivariate_normal(np.zeros(8), 0.5 * np.eye(8) + 0.5, ROWS)


def main():
    with tempfile.TemporaryDirectory() as folder:
        for name, X in generated():
            with open(os.path.join(folder, name + ".json"), "w") as handle:
                json.dump(StandardScaler().fit_transform(X).round(4).tolist(), handle)
        subprocess.run(["node", os.path.join(ROOT, "scripts", "compare_gap.mjs"), folder],
                       check=True)


if __name__ == "__main__":
    main()
