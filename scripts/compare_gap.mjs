// The gap statistic's chosen k on every row and on the page's sample, for each
// set scripts/compare_gap.py writes. Run through that script.
import fs from "node:fs";
import path from "node:path";
import { toRows } from "../web/src/cluster.js";
import { gapStatistic } from "../web/src/methods.js";
import { samples } from "../web/src/sample.js";

const ks = [2, 3, 4, 5, 6, 7, 8];
let same = 0, total = 0;

for (const file of fs.readdirSync(process.argv[2]).sort()) {
  const X = toRows(JSON.parse(fs.readFileSync(path.join(process.argv[2], file), "utf8")));
  const { G } = samples(X);
  const full = gapStatistic(X, ks, 42, 10).chosenK;
  const sampled = gapStatistic(G, ks, 42, 10).chosenK;
  total += 1;
  if (full === sampled) same += 1;
  console.log(`${file.replace(".json", "")}: ${full} on all rows, ${sampled} on ${G.length}`);
}
console.log(`\nsame k in ${same} of ${total} sets`);
