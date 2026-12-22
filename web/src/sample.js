import { mulberry32 } from "./cluster.js";

// The permutation test is linear in the rows but clusters them 217 times, and
// the other three tests are quadratic in them. These limits keep both built-in
// datasets whole for the permutation test.
export const PERMUTATION_LIMIT = 2000;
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
 * in the smaller sample is in the larger. */
export function samples(X) {
  return { P: subsample(X, PERMUTATION_LIMIT), S: subsample(X, HEAVY_LIMIT), total: X.length };
}
