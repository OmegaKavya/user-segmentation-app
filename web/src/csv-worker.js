// Holds the parsed upload. Reading a file near the size cap takes long enough
// to freeze the page, more so on a phone, so it happens here, and only the
// sampled rows the tests use are sent back.
import { parseCsv, numericColumns, matrix, standardise } from "./csv.js";
import { samples } from "./sample.js";

let rows, columns;

self.onmessage = async ({ data: { id, file, chosen } }) => {
  try {
    if (file) {
      const parsed = parseCsv(await file.text());
      if (parsed.length < 2) throw new Error("That file has no data rows.");
      // Numeric columns only. Anything else would need an encoding decision,
      // and guessing one silently is how this project went wrong the first time.
      const numeric = numericColumns(parsed);
      if (numeric.filter((c) => !c.refused).length < 2) {
        const left = numeric.filter((c) => c.refused).map((c) => `"${c.name}" ${c.refused}`);
        throw new Error(["Needs at least two numeric columns.", ...left.slice(0, 3)].join(" Column "));
      }
      rows = parsed;
      columns = numeric;
      self.postMessage({ id, columns });
      return;
    }
    const complete = matrix(rows, columns.filter((c) => chosen.includes(c.index)));
    self.postMessage({
      id,
      kept: complete.length,
      skipped: rows.length - 1 - complete.length,
      prepared: complete.length < 30 ? null : samples(standardise(complete)),
    });
  } catch (error) {
    self.postMessage({ id, error: String(error?.message || error) });
  }
};
