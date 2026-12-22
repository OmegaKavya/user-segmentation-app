import test from "node:test";
import assert from "node:assert";
import { createTasks } from "./tasks.js";
import { createPool, poolSize } from "./pool.js";
import { mulberry32 } from "./cluster.js";

// Workers that finish in an order unrelated to the one they were asked in.
class SlowWorker {
  postMessage(message) {
    if (message.data) { this.tasks = createTasks(message.data); return; }
    setTimeout(() => {
      this.onmessage({ data: message.name === "broken"
        ? { error: "boom" }
        : { result: this.tasks[message.name](message.args) } });
    }, Math.random() * 5);
  }

  terminate() {}
}

const rng = mulberry32(3);
const rows = Array.from({ length: 60 }, (_, i) => [i % 3 + rng(), rng(), rng()]);
const data = { P: rows, G: rows, S: rows };
const jobs = [2, 3, 4].flatMap((k) => [["observed", { k }], ["gap", { k }], ["null", { ks: [2, 3], r: k }]]);

async function withWorkers(body, Fake = SlowWorker) {
  const saved = globalThis.Worker;
  const cores = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  globalThis.Worker = Fake;
  Object.defineProperty(globalThis, "navigator", { value: { hardwareConcurrency: 8 }, configurable: true });
  try {
    await body();
  } finally {
    globalThis.Worker = saved;
    Object.defineProperty(globalThis, "navigator", cores);
  }
}

test("shared among workers, every task returns to its caller with the same numbers", () => withWorkers(async () => {
  const alone = createTasks(data);
  const pool = createPool(data);
  const results = await Promise.all(jobs.map(([name, args]) => pool.run(name, args)));
  assert.deepStrictEqual(results, jobs.map(([name, args]) => alone[name](args)));
}));

test("a task that fails on a worker fails the run instead of hanging it", () => withWorkers(async () => {
  const pool = createPool(data);
  const settled = await Promise.allSettled([pool.run("broken"), ...jobs.map(([n, a]) => pool.run(n, a))]);
  assert.match(settled[0].reason.message, /boom/);
  assert.ok(settled.some((s) => s.status === "rejected"));
  await assert.rejects(pool.run("observed", { k: 2 }), /boom/);
}));

test("the worker count leaves a core for the page and is lower on phones and small machines", () => {
  const phone = "Mozilla/5.0 (iPhone) Mobile/15E148";
  assert.deepStrictEqual([
    poolSize({ hardwareConcurrency: 16 }),
    poolSize({ hardwareConcurrency: 8, deviceMemory: 8 }),
    poolSize({ hardwareConcurrency: 8, deviceMemory: 4 }),
    poolSize({ hardwareConcurrency: 6, userAgent: phone }),
    poolSize({ hardwareConcurrency: 4 }),
    poolSize({ hardwareConcurrency: 2 }),
  ], [4, 4, 2, 2, 3, 1]);
});

// The whole run as the page receives it, for one seed, from one thread and
// from workers that answer out of order.
test("a run shared among workers posts exactly the results of a single thread", async () => {
  const posted = [];
  globalThis.self = { postMessage: (m) => posted.push(m) };
  await import("./worker.js");
  const X = Array.from({ length: 90 }, (_, i) => [i % 3 + rng(), (i % 3) * 2 + rng(), rng()]);
  const run = async () => {
    posted.length = 0;
    await globalThis.self.onmessage({ data: { X, ks: [2, 3, 4], repeats: 6 } });
    return posted.filter((m) => m.type !== "progress");
  };
  const alone = await run();
  assert.strictEqual(alone.at(-1).type, "done");
  await withWorkers(async () => assert.deepStrictEqual(await run(), alone));
});

test("on a single thread, progress goes out between tasks rather than at the end of a stage", async () => {
  const posted = [];
  globalThis.self = { postMessage: (m) => posted.push(m) };
  await import("./worker.js?single");
  const seen = new Set();
  let running = true;
  const watch = () => {
    seen.add(posted.filter((m) => m.type === "progress").length);
    if (running) setImmediate(watch);
  };
  watch();
  await globalThis.self.onmessage({ data: { X: rows, ks: [2, 3], repeats: 4 } });
  running = false;
  // The permutation stage alone posts a count of 0 and one for each of 6 tasks.
  for (const count of [2, 3, 4, 5, 6]) assert.ok(seen.has(count), `${count} progress messages: ${[...seen]}`);
});

// Each way a nested worker can let the run down, after some have answered.
const broken = {
  "cannot be constructed": class { constructor() { throw new Error("SecurityError"); } },
  "cannot be given the data": class extends SlowWorker { postMessage() { throw new Error("DataCloneError"); } },
  "fails to load": class extends SlowWorker {
    postMessage(message) { if (!message.data) setTimeout(() => this.onerror({ preventDefault() {} }), 1); }
  },
  "dies part way through": class extends SlowWorker {
    postMessage(message) {
      this.sent = (this.sent ?? 0) + 1;
      if (this.sent > 2) setTimeout(() => this.onerror({}), 1);
      else super.postMessage(message);
    }
  },
};

test("when workers fail, the unfinished tasks run on the thread that asked", async () => {
  const alone = createTasks(data);
  const expected = jobs.map(([name, args]) => alone[name](args));
  for (const [label, Fake] of Object.entries(broken)) {
    await withWorkers(async () => {
      const pool = createPool(data);
      assert.deepStrictEqual(await Promise.all(jobs.map(([n, a]) => pool.run(n, a))), expected, label);
      assert.deepStrictEqual(await pool.run(...jobs[0]), expected[0], label);
      pool.close();
    }, Fake);
  }
});
