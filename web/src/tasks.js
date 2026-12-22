// The independent pieces of the four tests. Each gives the same numbers
// wherever and in whatever order it runs.
import { observedRow, nullRow, silhouetteScorer, toRows } from "./cluster.js";
import { gapStatistic, stability, byAlgorithm } from "./methods.js";

export function createTasks({ P, G, S }) {
  const permuted = toRows(P), spread = toRows(G), heavy = toRows(S);
  // Built on first use and shared by every task that scores the same rows.
  let permutedScore, heavyScore;
  return {
    observed: ({ k }) => observedRow(permuted, k, 42, (permutedScore ??= silhouetteScorer(permuted))),
    null: ({ ks, r }) => nullRow(permuted, ks, r),
    gap: ({ k }) => gapStatistic(spread, [k], 42, 10).perK[0],
    algorithm: ({ name, ks }) => byAlgorithm(heavy, ks, 42, [name], (heavyScore ??= silhouetteScorer(heavy)))[name],
    stability: ({ name, ks }) => stability(heavy, ks, 42, name, 6),
  };
}
