// Every test runs here, and reports as each one finishes.
//
// Four analyses over seven values of k is a lot of arithmetic. Posting each
// result as it lands means the page fills in progressively instead of showing
// a spinner for the whole run, and the permutation test, which is the one that
// answers the headline question, is deliberately run first. The work is shared
// among further workers, and progress is counted as their tasks finish.
import { summarise } from "./cluster.js";
import { chooseK } from "./methods.js";
import { samples } from "./sample.js";
import { createPool } from "./pool.js";

const ALGORITHMS = ["kmeans", "gmm", "ward"];

self.onmessage = async (event) => {
  const { X, ks, repeats, prepared } = event.data;
  const post = (type, payload) => self.postMessage({ type, ...payload });
  let pool;
  try {
    // An upload arrives already sampled; the built-in datasets arrive whole.
    const { P, G, S, total } = prepared ?? samples(X);
    const size = (sample) => (sample.length < total ? sample.length : null);
    const sampled = { permutation: size(P), gap: size(G), evidence: size(S) };
    pool = createPool({ P, G, S });

    const stage = async (name, jobs) => {
      let done = 0;
      // Sent before the first result, so the verdict never appears to cover
      // rows it did not see.
      post("stage", { stage: name, sampled });
      post("progress", { done, total: jobs.length });
      return Promise.all(jobs.map(async ([task, args]) => {
        const result = await pool.run(task, args);
        done += 1;
        post("progress", { done, total: jobs.length });
        return result;
      }));
    };

    const permutation = await stage("permutation", [
      ...ks.map((k) => ["observed", { k }]),
      ...Array.from({ length: repeats }, (_, r) => ["null", { ks, r }]),
    ]);
    post("permutation", { result: summarise(permutation.slice(0, ks.length), permutation.slice(ks.length)) });

    const gap = await stage("gap", ks.map((k) => ["gap", { k }]));
    post("gap", { result: { perK: gap, chosenK: chooseK(gap) } });

    // Ward builds one tree for every k, so it is one task; the others are one
    // task per k.
    const split = ALGORITHMS.flatMap((name) => (name === "ward" ? [{ name, ks }]
      : ks.map((k) => ({ name, ks: [k] }))));
    const gather = (parts) => Object.fromEntries(ALGORITHMS.map((name) => [name,
      parts.flatMap((part, i) => (split[i].name === name ? part : []))]));

    post("algorithms", { result: gather(await stage("algorithms", split.map((args) => ["algorithm", args]))) });
    post("stability", { result: gather(await stage("stability", split.map((args) => ["stability", args]))) });

    post("done", {});
  } catch (error) {
    post("error", { message: String(error?.stack || error) });
  } finally {
    pool?.close();
  }
};
