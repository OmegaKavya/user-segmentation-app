import test from "node:test";
import assert from "node:assert";
import { createUploads } from "./upload.js";

// A worker whose reads finish when the test says so.
function reader() {
  const waiting = new Map(), sent = [];
  let id = 0;
  const ask = (message) => {
    sent.push(message);
    id += 1;
    const own = id;
    if (!message.file) return Promise.resolve({ id: own });
    return new Promise((resolve, reject) => {
      waiting.set(message.file, { ok: () => resolve({ id: own, columns: [message.file] }), fail: () => reject(new Error(message.file)) });
    });
  };
  return { uploads: createUploads(ask), waiting, sent };
}

test("a replaced file yields nothing, however and whenever its read ends", async () => {
  // Order the reads end in, and how the first one ends.
  for (const [order, outcome] of [[["a", "b"], "ok"], [["b", "a"], "ok"], [["a", "b"], "fail"], [["b", "a"], "fail"]]) {
    const { uploads, waiting, sent } = reader();
    const reads = { a: uploads.read("a"), b: uploads.read("b") };
    for (const name of order) {
      waiting.get(name)[name === "a" ? outcome : "ok"]();
      await new Promise((resolve) => { setImmediate(resolve); });
    }
    const label = `${order} ${outcome}`;
    assert.strictEqual(await reads.a, null, label);
    assert.deepStrictEqual((await reads.b).columns, ["b"], label);
    // Message n is answered with id n: "a" was stored as 1 and "b" as 2.
    assert.deepStrictEqual(sent.filter((m) => m.keep).map((m) => m.keep), [2], label);
    assert.deepStrictEqual(sent.filter((m) => m.discard).map((m) => m.discard), outcome === "ok" ? [1] : [], label);
  }
});

test("choosing something else abandons the read, and an error still wanted is thrown", async () => {
  const { uploads, waiting } = reader();
  const abandoned = uploads.read("a");
  uploads.cancel();
  waiting.get("a").ok();
  assert.strictEqual(await abandoned, null);

  const wanted = uploads.read("b");
  waiting.get("b").fail();
  await assert.rejects(wanted, /b/);
});
