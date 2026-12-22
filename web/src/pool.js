import { createTasks } from "./tasks.js";

// Where workers cannot be started from a worker, the tasks run here instead,
// one after another.
function inline(data) {
  let tasks, turn = Promise.resolve();
  return {
    run(name, args) {
      // Each task waits for a fresh turn of the event loop, so the one before
      // is reported as done before this one starts.
      const result = turn
        .then(() => new Promise((resolve) => { setTimeout(resolve, 0); }))
        .then(() => (tasks ??= createTasks(data))[name](args));
      turn = result.catch(() => {});
      return result;
    },
    close() {},
  };
}

/** How many workers to start: one core is left for the page, and each worker
 * holds its own copy of the rows, so the count is capped, lower on a phone or
 * a machine that reports little memory. */
export function poolSize({ hardwareConcurrency = 1, deviceMemory = 8, userAgent = "" } = {}) {
  const cap = deviceMemory <= 4 || /Mobi|Android/.test(userAgent) ? 2 : 4;
  return Math.min(cap, hardwareConcurrency - 1);
}

export function createPool(data) {
  const size = poolSize(globalThis.navigator);
  if (typeof Worker === "undefined" || size < 2) return inline(data);

  const queue = [];
  const workers = Array.from({ length: size }, () => {
    const worker = new Worker(new URL("./task-worker.js", import.meta.url), { type: "module" });
    worker.postMessage({ data });
    return worker;
  });
  const idle = workers.slice();
  let failure = null;

  const fail = (message) => {
    failure = new Error(message);
    for (const job of queue.splice(0)) job.reject(failure);
    for (const worker of workers) { worker.job?.reject(failure); worker.job = null; }
  };
  const next = () => {
    while (idle.length && queue.length) {
      const worker = idle.pop();
      worker.job = queue.shift();
      worker.postMessage({ name: worker.job.name, args: worker.job.args });
    }
  };
  for (const worker of workers) {
    worker.onmessage = ({ data: message }) => {
      const { job } = worker;
      // Left on the worker until then, so that a failure rejects it as well.
      if (message.error) { fail(message.error); return; }
      worker.job = null;
      idle.push(worker);
      job?.resolve(message.result);
      next();
    };
    worker.onerror = (event) => fail(event.message || "A calculation worker failed to start.");
  }

  return {
    run(name, args) {
      if (failure) return Promise.reject(failure);
      return new Promise((resolve, reject) => {
        queue.push({ name, args, resolve, reject });
        next();
      });
    },
    close: () => workers.forEach((worker) => worker.terminate()),
  };
}
