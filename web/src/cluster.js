// Cluster validity, in the browser.
//
// A direct port of analysis/validity.py. The two share one trivially
// reproducible generator, so they draw the same random numbers and agree
// exactly rather than approximately; scripts/verify_cluster.mjs checks that.

export function mulberry32(a) {
  return function next() {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The generator as it stands after `skip` draws, without making them. */
export const mulberry32At = (seed, skip) => mulberry32((seed + Math.imul(0x6d2b79f5, skip)) | 0);

const integers = (rng, n) => Math.floor(rng() * n);

function permutation(rng, values) {
  const out = values.slice();
  for (let i = out.length - 1; i > 0; i -= 1) {
    const j = integers(rng, i + 1);
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

function chooseWeighted(rng, weights) {
  let sum = 0;
  for (const w of weights) sum += w;
  const target = rng() * sum;
  let total = 0;
  for (let i = 0; i < weights.length; i += 1) {
    total += weights[i];
    if (total >= target) return i;
  }
  return weights.length - 1;
}

// Stops once the sum reaches `limit`: no term is negative, so the full sum
// could only be larger, and every caller discards it either way.
function sqdist(a, b, limit = Infinity) {
  const n = a.length;
  let total = 0, i = 0;
  while (i < n) {
    const end = Math.min(i + 32, n);
    for (; i < end; i += 1) { const d = a[i] - b[i]; total += d * d; }
    if (total >= limit) break;
  }
  return total;
}

/** Rows as typed arrays, which the distance loops run several times faster on. */
export const toRows = (X) => X.map((row) => (row instanceof Float64Array ? row : Float64Array.from(row)));

/** Lloyd's algorithm with k-means++ seeding. */
export function kmeans(X, k, seed = 42, iters = 60) {
  const rng = mulberry32(seed);
  const n = X.length, d = X[0].length;

  const centres = [X[integers(rng, n)].slice()];
  // Each point's distance to its nearest centre, updated as centres are added.
  const d2 = X.map((p) => sqdist(p, centres[0]));
  for (let c = 1; c < k; c += 1) {
    const total = d2.reduce((a, b) => a + b, 0);
    const next = (total <= 0 ? X[integers(rng, n)] : X[chooseWeighted(rng, d2)]).slice();
    centres.push(next);
    if (c < k - 1) {
      for (let i = 0; i < n; i += 1) d2[i] = Math.min(d2[i], sqdist(X[i], next, d2[i]));
    }
  }

  let labels = new Int32Array(n);
  for (let it = 0; it < iters; it += 1) {
    let moved = false;
    for (let i = 0; i < n; i += 1) {
      let best = 0, bestD = Infinity;
      for (let j = 0; j < k; j += 1) {
        const dist = sqdist(X[i], centres[j], bestD);
        if (dist < bestD) { bestD = dist; best = j; }
      }
      if (labels[i] !== best) { labels[i] = best; moved = true; }
    }
    if (!moved && it > 0) break;
    const sums = Array.from({ length: k }, () => new Float64Array(d));
    const counts = new Array(k).fill(0);
    for (let i = 0; i < n; i += 1) {
      const mean = sums[labels[i]], row = X[i];
      counts[labels[i]] += 1;
      for (let f = 0; f < d; f += 1) mean[f] += row[f];
    }
    for (let j = 0; j < k; j += 1) {
      if (!counts[j]) continue;
      for (let f = 0; f < d; f += 1) sums[j][f] /= counts[j];
      centres[j] = sums[j];
    }
  }

  let inertia = 0;
  for (let i = 0; i < n; i += 1) inertia += sqdist(X[i], centres[labels[i]]);
  return { labels, inertia, centres };
}

/** Mean silhouette, on a subsample when the data is large.
 *
 * Returns a scorer for labellings of X. The distances between the sampled
 * points do not depend on the labels, so they are computed once and reused
 * for every k and every algorithm scored on the same data.
 */
export function silhouetteScorer(X, sample = 400, seed = 42) {
  const rng = mulberry32(seed);
  const n = X.length;
  const idx = n > sample
    ? permutation(rng, Array.from({ length: n }, (_, i) => i)).slice(0, sample)
    : Array.from({ length: n }, (_, i) => i);
  const m = idx.length;

  const distance = new Float64Array(m * m);
  for (let i = 0; i < m; i += 1) {
    for (let j = i + 1; j < m; j += 1) {
      const d = Math.sqrt(sqdist(X[idx[i]], X[idx[j]]));
      distance[i * m + j] = d;
      distance[j * m + i] = d;
    }
  }

  return (labels) => {
    const ls = idx.map((i) => labels[i]);
    const groups = [...new Set(ls)];
    if (groups.length < 2) return 0;
    const size = Math.max(...groups) + 1;
    const sums = new Float64Array(size), counts = new Float64Array(size);

    let total = 0;
    for (let i = 0; i < m; i += 1) {
      sums.fill(0); counts.fill(0);
      for (let j = 0; j < m; j += 1) {
        if (i === j) continue;
        sums[ls[j]] += distance[i * m + j];
        counts[ls[j]] += 1;
      }
      if (counts[ls[i]] === 0) continue;
      const a = sums[ls[i]] / counts[ls[i]];
      let b = Infinity;
      for (const g of groups) {
        if (g === ls[i] || counts[g] === 0) continue;
        b = Math.min(b, sums[g] / counts[g]);
      }
      total += (b - a) / Math.max(a, b);
    }
    return total / m;
  };
}

export const silhouette = (X, labels, sample = 400, seed = 42) => silhouetteScorer(X, sample, seed)(labels);

/** Each column permuted on its own: marginals kept, joint structure gone. */
export function shuffled(X, rng) {
  const n = X.length, d = X[0].length;
  const out = Array.from({ length: n }, () => new Float64Array(d));
  for (let f = 0; f < d; f += 1) {
    const col = permutation(rng, X.map((row) => row[f]));
    for (let i = 0; i < n; i += 1) out[i][f] = col[i];
  }
  return out;
}

// The assessment is split into pieces that do not depend on one another, so
// they can run on several workers and still give the numbers a single pass
// would.

/** The real data clustered at one k. */
export function observedRow(X, k, seed = 42, score = silhouetteScorer(X, 400, seed)) {
  const { labels, inertia } = kmeans(X, k, seed);
  const sizes = [];
  for (let j = 0; j < k; j += 1) sizes.push(labels.reduce((a, l) => a + (l === j ? 1 : 0), 0));
  return { k, inertia, silhouette: score(labels), sizes };
}

/** Silhouette at each k on shuffled copy number `r`. */
export function nullRow(X, ks, r, seed = 42) {
  // One shuffle takes a draw per row but one, in every column.
  const Z = shuffled(X, mulberry32At(seed, r * X[0].length * (X.length - 1)));
  const score = silhouetteScorer(Z, 400, seed);
  return ks.map((k) => score(kmeans(Z, k, seed + r).labels));
}

/** One verdict across every k.
 *
 * Testing seven values of k is seven chances to clear a threshold. The
 * max-statistic permutation test handles that by construction: each shuffled
 * copy is scored at every k and only its best is kept, so the null is the
 * distribution of "the best silhouette anyone could get by searching over k".
 * No correction is needed afterwards, and none is possible anyway, since with
 * R shuffles the smallest attainable p is 1/(R+1).
 */
export function summarise(observed, nulls) {
  const repeats = nulls.length;
  const perK = observed.map((row, i) => {
    const values = nulls.map((scores) => scores[i]);
    const mean = values.reduce((a, b) => a + b, 0) / repeats;
    const sd = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / repeats);
    return { ...row, nullMean: mean, nullSd: sd, z: sd > 0 ? (row.silhouette - mean) / sd : 0 };
  });
  const nullBest = nulls.map((scores) => Math.max(...scores));

  const best = perK.reduce((a, b) => (b.silhouette > a.silhouette ? b : a));
  const beaten = nullBest.filter((v) => v >= best.silhouette).length;
  return {
    perK,
    verdict: {
      bestK: best.k,
      bestSilhouette: best.silhouette,
      nullBestMean: nullBest.reduce((a, b) => a + b, 0) / repeats,
      p: (1 + beaten) / (1 + repeats),
      repeats,
    },
  };
}

/** The whole assessment in one pass. */
export function assess(X, { ks = [2, 3, 4, 5, 6, 7, 8], repeats = 30, seed = 42 } = {}) {
  const rows = toRows(X);
  const score = silhouetteScorer(rows, 400, seed);
  return summarise(
    ks.map((k) => observedRow(rows, k, seed, score)),
    Array.from({ length: repeats }, (_, r) => nullRow(rows, ks, r, seed)),
  );
}
