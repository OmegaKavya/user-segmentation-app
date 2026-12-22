import { mulberry32 } from "./cluster.js";

// The permutation test is linear in the rows but clusters them 217 times. The
// gap statistic is linear too, with fewer clusterings, and its choice of k is
// the most sensitive to sampling. Algorithms and stability are quadratic. These
// limits keep both built-in datasets whole for the first two.
export const PERMUTATION_LIMIT = 2000;
export const GAP_LIMIT = 1000;
export const HEAVY_LIMIT = 500;

function subsample(X, limit, seed = 42) {
  if (X.length <= limit) return X;
  const rng = mulberry32(seed);
  const idx = Array.from({ length: X.length }, (_, i) => i);
  for (let i = idx.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  return idx.slice(0, limit).sort((a, b) => a - b).map((i) => X[i]);
}

/** The rows each group of tests runs on. Same seed and shuffle, so every row
 * in a smaller sample is in the larger ones. */
export function samples(X) {
  return {
    P: subsample(X, PERMUTATION_LIMIT),
    G: subsample(X, GAP_LIMIT),
    S: subsample(X, HEAVY_LIMIT),
    total: X.length,
  };
}
