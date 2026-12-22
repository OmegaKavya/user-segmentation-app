/**
 * CSV parsing and column preparation for uploaded datasets.
 *
 * The upload used to split every line on every comma, so a quoted number
 * such as "1,200" became two cells and every column after it shifted by one.
 * This follows RFC 4180: fields may be quoted, quoted fields may contain
 * commas, newlines and doubled quotes ("").
 */

// Parsing holds every cell as a string at once, which measured about 13 times
// the file's size in heap (Node, a file of short numeric cells). At 20 MB that
// is under 300 MB; at 100 MB it is well over a gigabyte, which is enough for
// the browser to kill the tab, and sooner on a phone.
export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;

// Rounded up to a tenth so a file just over the cap never reads as the cap
// itself ("20 MB ... capped at 20 MB"). Multiplying before dividing by a
// power of two keeps whole byte counts exact.
const megabytes = (bytes) => Math.ceil((bytes * 10) / (1024 * 1024)) / 10;

/** Why a file of this size is refused, or null when it can be read. */
export function uploadSizeError(bytes) {
  if (bytes <= MAX_UPLOAD_BYTES) return null;
  return `That file is ${megabytes(bytes)} MB. Uploads are parsed in your browser and are capped at `
    + `${megabytes(MAX_UPLOAD_BYTES)} MB so the tab does not run out of memory. A random sample of the `
    + "rows answers the same question.";
}

export function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  let line = 1;
  let quoteLine = 0;
  const src = text.replace(/^﻿/, "");

  for (let i = 0; i < src.length; i += 1) {
    const ch = src[i];
    if (quoted) {
      if (ch === '"') {
        if (src[i + 1] === '"') { field += '"'; i += 1; }
        else quoted = false;
      } else {
        if (ch === "\n" || (ch === "\r" && src[i + 1] !== "\n")) line += 1;
        field += ch;
      }
    } else if (ch === '"' && field === "") {
      quoted = true;
      quoteLine = line;
    } else if (ch === ",") {
      row.push(field); field = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      line += 1;
      row.push(field); field = "";
      rows.push(row); row = [];
    } else {
      field += ch;
    }
  }
  // Otherwise everything after a stray quote becomes one cell and the file
  // looks like it has a single short row, with no hint why.
  if (quoted) {
    throw new Error(`A quote opened on line ${quoteLine} is never closed, so the rest of the file `
      + "cannot be split into cells. Check that line for a stray \" character.");
  }
  if (field !== "" || row.length) { row.push(field); rows.push(row); }
  return rows.filter((r) => r.some((cell) => cell.trim() !== ""));
}

// Number() also accepts 0x1A, 0b101, 0o17 and Infinity, none of which is a
// measurement a CSV column means.
const DECIMAL = /^[+-]?(\d+(\.\d*)?|\.\d+)(e[+-]?\d+)?$/i;

// Thousands as 1,234,567 or in Indian grouping as 12,34,567. The first group
// never starts with 0, so the comma in "0,125" is not a thousands separator.
const GROUPED = /^[+-]?[1-9](\d{0,2}(,\d{3})+|\d?(,\d\d)*,\d{3})(\.\d*)?(e[+-]?\d+)?$/i;

/** A cell as a finite decimal number, allowing thousands separators, or NaN. */
export function toNumber(cell) {
  if (cell === undefined) return NaN;
  // Spreadsheets and typesetting write a true minus sign as often as a hyphen.
  const trimmed = String(cell).trim().replace(/^\u2212/, "-");
  const plain = GROUPED.test(trimmed) ? trimmed.replaceAll(",", "") : trimmed;
  if (!DECIMAL.test(plain)) return NaN;
  const value = Number(plain);
  return Number.isFinite(value) ? value : NaN;
}

// "0,5" or "1.234,56": the comma is the decimal point here, so "1,250" in the
// same column would be read a thousand times too large.
const DECIMAL_COMMA = /^[+-]?(\d+|\d{1,3}(\.\d{3})+),\d+(e[+-]?\d+)?$/i;

function usesDecimalComma(cell) {
  const text = cell === undefined ? "" : cell.trim();
  return text.includes(",") && DECIMAL_COMMA.test(text) && !GROUPED.test(text);
}

// "1.234.567": dots group the thousands, so "1.200" beside it means 1200.
const DOT_GROUPED = /^[+-]?\d{1,3}(\.\d{3}){2,}$/;
const usesDotGrouping = (cell) => cell !== undefined && DOT_GROUPED.test(cell.trim());

// A number with a currency sign, percent sign, accounting brackets, or spaces
// or apostrophes between thousands. These are not read, only recognised, so
// that such a column can say why it is left out.
function isDecorated(cell) {
  const text = cell.trim();
  const inner = text.startsWith("(") && text.endsWith(")") ? text.slice(1, -1) : text;
  const bare = inner.replace(/^(rs\.?|inr|usd|eur|gbp)|[$\u20ac\u00a3\u00a5\u20b9%'\u2019\s]/gi, "");
  return bare !== text && !Number.isNaN(toNumber(bare));
}

// Ways of writing numbers that reading cell by cell would get wrong.
const MISREAD = [
  [usesDecimalComma, "uses decimal commas; save it with decimal points"],
  [usesDotGrouping, "groups thousands with dots; save it as plain numbers"],
];

// What R (NA), pandas (NaN, <NA>), databases (null, \N), Excel (#N/A and its
// other errors), Python (None) and hand-kept sheets ("?", "-", "missing") write
// for an empty cell. Matched whole, so "-5" and ".5" are still numbers.
const MISSING_MARKERS = new Set(["", "na", "n/a", "n.a.", "#n/a", "nan", "null", "none", "?", "-", ".",
  "<na>", "<null>", "\\n", "#value!", "#div/0!", "#ref!", "#num!", "nil", "missing", "unknown",
  "not available", "not applicable"]);

const isMissing = (cell) => cell === undefined || MISSING_MARKERS.has(String(cell).trim().toLowerCase());

// Columns that are numeric but are labels, not measurements. Clustering on a
// row id or a postcode finds structure in how the file was numbered. Names
// are split into words (snake_case, camelCase, "IDNumber", "S.No") so that
// "userId" is an id but "paid", "valid" and "Lipid" are not. Only the last
// word names what a column holds: "pin" is a PIN code, "pin_count" a measure.
// The one exception is a leading "id" or "uid", as in "id_user" or
// "ID_Customer", which names the column for the id before it says whose,
// unless the last word still names a measure, as in "id_count" or "ID Score".
const IDENTIFIER_WORDS = new Set(["id", "uid", "uuid", "guid", "zip", "zipcode", "postcode",
  "postalcode", "pin", "pincode", "phone", "phonenumber", "mobile", "telephone"]);
// "customer_no", "account_number", "No." and "IDNumber" are numbers that
// label a row; a measure names what it counts last ("number_of_visits").
const NUMBER_WORDS = new Set(["no", "nr", "num", "number"]);
// A week, month or version number is ordered and spaced like a measure, so
// "Week Number" and "version_no" stay ticked.
const ORDINAL_STEMS = new Set(["second", "minute", "hour", "day", "week", "month", "quarter", "year",
  "version", "ver", "release", "revision", "rev"]);
const LEADING_ID_WORDS = new Set(["id", "uid"]);
const MEASURE_WORDS = new Set(["count", "score", "weight", "total", "sum", "rate", "amount", "avg",
  "average", "mean"]);
const SERIAL_NUMBER = /^((s|sr|sl|serial|row|seq)(n|no|nr|num|number)|serial|seq|row)$/;
// "price_index" and "BodyMassIndex" are measures, so index counts only as the
// whole name. pandas' reset_index() writes a lowercase "index"; a capitalised
// "Index" is as likely a score, so case matters for the bare word.
const isRowIndex = (raw, words) => raw === "index" || raw === "idx" || /^row (index|idx)$/.test(words.join(" "));

// Loops rather than patterns: a header is a stranger's text, and a pattern that
// backtracks over a long run of digits or capitals hangs the CSV worker.
function withoutTrailingDigits(word) {
  let end = word.length;
  while (end && word[end - 1] >= "0" && word[end - 1] <= "9") end -= 1;
  return word.slice(0, end);
}
const isDigits = (word) => withoutTrailingDigits(word) === "";

// A number after a postcode or phone word can be a second field ("zip5",
// "phone2", "zip_5") or part of a measure's name ("mobile_2019", "iPhone 12",
// "pin_3"). A single digit after a postcode or phone word is read as the first;
// anything else is decided by whether the values are long enough to be codes.
const CODE_LENGTHS = new Map([["zip", 4], ["zipcode", 4], ["postcode", 4], ["postalcode", 4],
  ["pincode", 4], ["pin", 5], ["phone", 7], ["phonenumber", 7], ["mobile", 7], ["telephone", 7]]);

function isNumberedCode(raw, words, cells) {
  const stems = words.slice();
  let digits = 0;
  while (stems.length && isDigits(stems.at(-1))) digits += stems.pop().length;
  if (stems.length) {
    const last = stems.pop(), stem = withoutTrailingDigits(last);
    digits += last.length - stem.length;
    stems.push(stem);
  }
  const word = [stems.slice(-2).join(""), stems.at(-1)].find((w) => CODE_LENGTHS.has(w));
  if (!digits || !word) return false;
  if (digits === 1 && word !== "pin" && !/iphone/i.test(raw)) return true;
  return cells.every((cell) => {
    const code = cell.trim().replace(/^\+/, "");
    return isDigits(code) && code.length >= CODE_LENGTHS.get(word);
  });
}

function looksLikeIdentifier(header, cells) {
  const raw = header.trim();
  // A blank header or pandas' "Unnamed: 0" (or "Unnamed: 0.1" once such a
  // file is read and written again) is an index written by to_csv().
  if (raw === "" || /^unnamed: ?\d+(\.\d+)?$/i.test(raw)) return true;
  // "#" reads as "no", so "Cust#" and "Item #" are numbers that label a row
  // and "# of visits" is a count, by the same rules as the words.
  const words = raw.replace(/#/g, " no ")
    .replace(/([A-Z])([A-Z][a-z])/g, "$1 $2").replace(/([a-z\d])([A-Z])/g, "$1 $2")
    .toLowerCase().split(/[^a-z\d]+/).filter(Boolean);
  // A header of other punctuation only is a row number too.
  if (words.length === 0) return true;
  const last = words.at(-1);
  const countOf = words.some((w, i) => NUMBER_WORDS.has(w) && words[i + 1] === "of");
  return isRowIndex(raw, words) || IDENTIFIER_WORDS.has(last) || isNumberedCode(raw, words, cells)
    || (NUMBER_WORDS.has(last) && !ORDINAL_STEMS.has(words.at(-2)))
    || (LEADING_ID_WORDS.has(words[0]) && !MEASURE_WORDS.has(last) && !countOf)
    || IDENTIFIER_WORDS.has(words.slice(-2).join(""))
    || SERIAL_NUMBER.test(words.join(""));
}

// Whole numbers that never repeat label their rows, whatever their order or
// gaps. Measurements repeat or carry decimals.
function looksLikeLabels(cells) {
  const values = cells.map(toNumber);
  return values.every(Number.isInteger) && new Set(values).size === values.length;
}

// All capitals "NO" is as likely nitric oxide as "number", so there the values
// decide.
const startsTicked = (name, filled) => (name.trim() === "NO" ? !looksLikeLabels(filled) : !looksLikeIdentifier(name, filled));

/**
 * The numeric columns of a parsed CSV, each marked with whether it should be
 * included by default. Blank cells and markers such as NA are missing values.
 * A column is offered when at least half the sample is numbers; a mostly empty
 * one would cost most of the rows if ticked. No list of markers is complete, so
 * a column with other text among its numbers is offered too, unticked, with
 * that text, rather than disappearing. A column written with decimal commas,
 * dots for thousands or symbols is listed with the reason it is `refused`,
 * since guessing at it would change values; for the first two every row is
 * checked, not only the sample.
 */
export function numericColumns(rows) {
  const [header, ...body] = rows;
  const sample = body.slice(0, 40);
  return header.flatMap((name, index) => {
    const filled = sample.map((r) => r[index]).filter((cell) => !isMissing(cell));
    const text = filled.filter((cell) => Number.isNaN(toNumber(cell)));
    const numbers = filled.length - text.length;
    const column = { name: name.trim() || `column ${index + 1}`, index };
    const refuse = (refused) => [{ ...column, include: false, refused }];
    const half = (count) => count > 0 && count * 2 >= sample.length;
    for (const [misread, reason] of MISREAD) {
      if (half(numbers + text.filter(misread).length) && body.some((r) => misread(r[index]))) return refuse(reason);
    }
    if (!half(numbers)) {
      return half(numbers + text.filter(isDecorated).length)
        ? refuse("has symbols or spaces in its numbers; save it as plain numbers")
        : [];
    }
    return text.length
      ? [{ ...column, include: false, text: text[0].trim() }]
      : [{ ...column, include: startsTicked(name, filled) }];
  });
}

/**
 * The rows complete in every chosen column, as numbers. A row with a missing
 * or non-numeric cell in any chosen column is left out rather than imputed.
 */
export function matrix(rows, columns) {
  return rows.slice(1)
    .map((r) => columns.map((c) => toNumber(r[c.index])))
    .filter((values) => values.every((v) => Number.isFinite(v)));
}

/** Centre and scale each column, which is what makes distances comparable. */
export function standardise(rows) {
  const n = rows.length, d = rows[0].length;
  const mean = new Array(d).fill(0);
  for (const r of rows) for (let c = 0; c < d; c += 1) mean[c] += r[c] / n;
  const sd = new Array(d).fill(0);
  for (const r of rows) for (let c = 0; c < d; c += 1) sd[c] += (r[c] - mean[c]) ** 2 / n;
  for (let c = 0; c < d; c += 1) sd[c] = Math.sqrt(sd[c]) || 1;
  return rows.map((r) => r.map((v, c) => (v - mean[c]) / sd[c]));
}
