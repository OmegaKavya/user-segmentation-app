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

  const { kept, skipped, prepared } = await send({ id: 3, chosen: [0, 1] });
  assert.deepStrictEqual([kept, skipped, prepared.total], [2499, 1, 2499]);
  assert.deepStrictEqual([prepared.P.length, prepared.S.length], [2000, 500]);
});

test("a file left with too few columns says which were refused and why", async () => {
  const body = Array.from({ length: 40 }, (_, i) => `${i},"0,${i}"`).join("\n");
  assert.match((await send({ id: 9, file: file(`a,price\n${body}`) })).error,
    /two numeric columns\. Column "price" uses decimal commas/);
});
