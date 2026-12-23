// Holds the parsed upload. Reading a file near the size cap takes long enough
// to freeze the page, more so on a phone, so it happens here, and only the
// sampled rows the tests use are sent back.
import { parseCsv, numericColumns, matrix, standardise } from "./csv.js";
import { samples } from "./sample.js";

// Parsed files by the id of the request that read them. The page says which
// one it shows, since a file read later is not always the one picked later.
const files = new Map();
// The last file asked for.
let newest;

self.onmessage = async ({ data: { id, file, chosen, stored, keep, discard } }) => {
  try {
    if (keep !== undefined || discard !== undefined) {
      // Older files are finished with; a newer one may still be wanted.
      for (const held of files.keys()) if (held === discard || held < keep) files.delete(held);
      self.postMessage({ id });
      return;
    }
    if (file) {
      newest = id;
      const contents = await file.text();
      // A later pick has arrived while this one was loading. Parsing it would
      // hold one more large file in memory for nothing.
      if (id !== newest) {
        self.postMessage({ id, superseded: true });
        return;
      }
      const parsed = parseCsv(contents);
      if (parsed.length < 2) throw new Error("That file has no data rows.");
      // Numeric columns only. Anything else would need an encoding decision,
      // and guessing one silently is how this project went wrong the first time.
      const numeric = numericColumns(parsed);
      if (numeric.filter((c) => !c.refused).length < 2) {
        const left = numeric.filter((c) => c.refused).map((c) => `"${c.name}" ${c.refused}`);
        // A header read as one cell, with another separator in it.
        if (parsed[0].length === 1 && /[;\t|]/.test(parsed[0][0])) {
          left.push("This file is not separated by commas; save it as comma separated.");
          throw new Error(left.join(" "));
        }
        throw new Error(["Needs at least two numeric columns.", ...left.slice(0, 3)].join(" Column "));
      }
      files.set(id, { rows: parsed, columns: numeric });
      self.postMessage({ id, columns: numeric });
      return;
    }
    if (!files.has(stored)) throw new Error("The file is no longer loaded. Upload it again.");
    const { rows, columns } = files.get(stored);
    const complete = matrix(rows, columns.filter((c) => chosen.includes(c.index)));
    // Without two that vary there are no groups to look for, and the tests
    // would still return a verdict.
    const varying = chosen.filter((_, c) => complete.some((row) => row[c] !== complete[0][c]));
    if (complete.length >= 30 && varying.length < 2) {
      throw new Error("Fewer than two of the chosen columns vary: the rest hold the same value in every row.");
    }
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
