// Sampled against full, for each dataset in the file scripts/compare_sampled.py
// writes. Run through that script.
import fs from "node:fs";
import { assess, toRows } from "../web/src/cluster.js";
import { gapStatistic, stability, byAlgorithm } from "../web/src/methods.js";
import { samples } from "../web/src/sample.js";

const ks = [2, 3, 4, 5, 6, 7, 8];
const best = (rows, key) => rows.reduce((a, b) => (b[key] > a[key] ? b : a));

function evidence(X, spread = X) {
  const algorithms = byAlgorithm(X, ks, 42);
  const agreement = best(["kmeans", "gmm", "ward"].flatMap((a) => stability(X, ks, 42, a, 6)), "ari");
  return {
    gapK: gapStatistic(spread, ks, 42, 10).chosenK,
    ari: agreement.ari,
    peaks: Object.fromEntries(Object.entries(algorithms).map(([name, rows]) => {
      const { k, silhouette } = best(rows, "silhouette");
      return [name, { k, silhouette }];
    })),
  };
}

const show = (label, value) => console.log(label, JSON.stringify(value,
  (_, v) => (typeof v === "number" ? Math.round(v * 1000) / 1000 : v)));

for (const [name, data] of Object.entries(JSON.parse(fs.readFileSync(process.argv[2], "utf8")))) {
  const X = toRows(data), { P, G, S } = samples(X);
  if (P.length < X.length) {
    show(`${name} permutation, all ${X.length} rows`, assess(X, { ks }).verdict);
    show(`${name} permutation, ${P.length} sampled`, assess(P, { ks }).verdict);
  }
  show(`${name} other tests, all ${X.length} rows`, evidence(X));
  show(`${name} other tests, ${S.length} sampled, gap on ${G.length}`, evidence(S, G));
}
