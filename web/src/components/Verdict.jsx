import React from "react";
import "./Verdict.css";

// The headline. A silhouette that does not beat the shuffled null means the
// partition is arbitrary, however tidy the chart looks, so that comparison is
// what gets the large type rather than the silhouette on its own.
// The permutation test already accounts for searching over k, so this is a
// plain threshold rather than a corrected one.
const ALPHA = 0.05;

export function readVerdict(result) {
  if (!result?.verdict) return null;
  const { verdict, perK } = result;
  const peak = perK.find((r) => r.k === verdict.bestK) ?? perK[0];
  return { verdict, peak, real: verdict.p <= ALPHA };
}

export default function Verdict({ result }) {
  const v = readVerdict(result);
  if (!v) return null;

  return (
    <div className={`verdict ${v.real ? "yes" : "no"}`}>
      <p className="eyebrow">The answer</p>
      <h3>{v.real ? "Yes, there is structure here" : "No evidence that these clusters are real"}</h3>

      {v.real ? (
        <p>
          At <b>k = {v.verdict.bestK}</b> the silhouette is{" "}
          <b>{v.verdict.bestSilhouette.toFixed(3)}</b>, against{" "}
          {v.verdict.nullBestMean.toFixed(3)} for a shuffled copy's best k, on
          average. <b>p = {v.verdict.p.toFixed(3)}</b> over{" "}
          {v.verdict.repeats} shuffles. The structure is in how the columns
          relate to each other, not in any one of them.
        </p>
      ) : (
        <p>
          The best any k manages is a silhouette of{" "}
          <b>{v.verdict.bestSilhouette.toFixed(3)}</b> at k = {v.verdict.bestK},
          against {v.verdict.nullBestMean.toFixed(3)} for a shuffled copy's best
          k, on average. <b>p = {v.verdict.p.toFixed(3)}</b> over{" "}
          {v.verdict.repeats} shuffles, above the usual cut-off of {ALPHA}. With
          every relationship between the columns destroyed, k-means does this
          well too often for the groups to count as more than chance. That is
          not proof that there are none.
        </p>
      )}
    </div>
  );
}
