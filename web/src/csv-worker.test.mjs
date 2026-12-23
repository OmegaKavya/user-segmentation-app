import test from "node:test";
import assert from "node:assert";

const posted = [];
globalThis.self = { postMessage: (m) => posted.push(m) };
await import("./csv-worker.js");

async function send(message) {
  await self.onmessage({ data: message });
  return posted.at(-1);
}
const file = (text) => ({ text: async () => text });

test("the upload is prepared in the worker, and a rejected file keeps the previous one", async () => {
  const body = Array.from({ length: 2500 }, (_, i) => `${i % 7},${i === 4 ? "" : i % 11},x`).join("\n");
  const { columns } = await send({ id: 1, file: file(`a,b,label\n${body}`) });
  assert.deepStrictEqual(columns.map((c) => c.name), ["a", "b"]);

  assert.match((await send({ id: 2, file: file("only,text\nx,y") })).error, /two numeric columns/);

  const { kept, skipped, prepared } = await send({ id: 3, chosen: [0, 1], stored: 1 });
  assert.deepStrictEqual([kept, skipped, prepared.total], [2499, 1, 2499]);
  assert.deepStrictEqual([prepared.P.length, prepared.G.length, prepared.S.length], [2000, 1000, 500]);
});

test("a file left with too few columns says which were refused and why", async () => {
  const body = Array.from({ length: 40 }, (_, i) => `${i},"0,${i}"`).join("\n");
  assert.match((await send({ id: 9, file: file(`a,price\n${body}`) })).error,
    /two numeric columns\. Column "price" uses decimal commas/);
});

test("the rows used are those of the file the page kept, whichever was read last", async () => {
  const csv = (n) => file(`a,b\n${Array.from({ length: n }, (_, i) => `${i},${i % 5}`).join("\n")}`);
  const prepare = async (stored) => (await send({ id: 99, chosen: [0, 1], stored })).kept;
  await send({ id: 20, file: csv(40) });
  await send({ id: 22, file: csv(60) });
  // The older pick finishes reading last.
  await send({ id: 21, file: csv(50) });
  await send({ id: 23, keep: 22 });
  assert.strictEqual(await prepare(22), 60);
  assert.match((await send({ id: 24, chosen: [0, 1], stored: 21 })).error, /no longer loaded/);
  await send({ id: 25, file: csv(70) });
  await send({ id: 26, discard: 25 });
  assert.strictEqual(await prepare(22), 60);
  assert.match((await send({ id: 27, chosen: [0, 1], stored: 25 })).error, /no longer loaded/);
});

test("columns that never vary get an error rather than a verdict", async () => {
  const body = Array.from({ length: 40 }, (_, i) => `${i % 9},7,${i % 5}`).join("\n");
  await send({ id: 30, file: file(`a,same,b\n${body}`) });
  assert.match((await send({ id: 31, chosen: [0, 1], stored: 30 })).error, /Fewer than two .* vary/);
  assert.strictEqual((await send({ id: 32, chosen: [0, 1, 2], stored: 30 })).kept, 40);
});

test("a file with another separator is named as the trouble", async () => {
  for (const separator of [";", "\t", "|"]) {
    const text = ["a", "b"].join(separator) + "\n" + ["1", "2"].join(separator);
    assert.match((await send({ id: 40, file: file(text) })).error, /not separated by commas/, separator);
  }
});

test("a file overtaken while it was loading is not parsed", async () => {
  let release;
  const slow = { text: () => new Promise((resolve) => { release = () => resolve('a,b\n"never closed'); }) };
  const first = self.onmessage({ data: { id: 50, file: slow } });
  await send({ id: 51, file: file("a,b\n1,2\n2,3") });
  release();
  await first;
  // Parsing the slow file would have answered with its unclosed quote.
  assert.deepStrictEqual(posted.at(-1), { id: 50, superseded: true });
  await send({ id: 52, keep: 51 });
});
