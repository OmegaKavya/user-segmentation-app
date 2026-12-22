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

// The column policy, all of it below: how a cell is read, when a column is
// offered, when it is refused and when it starts ticked. The order of concern
// is that reading a number wrongly changes results without a word, while an
// unticked box is one click from ticked.
//
// Patterns here must stay linear: a header or cell is a stranger's text, and
// one that backtracks over a long run of characters hangs the CSV worker.

/* ---- reading a cell ------------------------------------------------- */

// Every check on a cell sees it this way. Spreadsheets and typesetting write a
// true minus sign as often as a hyphen.
const clean = (cell) => (cell === undefined ? "" : String(cell).trim().replace(/^\u2212/, "-"));

// Number() also accepts 0x1A, 0b101, 0o17 and Infinity, none of which is a
// measurement a CSV column means.
const DECIMAL = /^[+-]?(\d+(\.\d*)?|\.\d+)(e[+-]?\d+)?$/i;

// Thousands as 1,234,567 or in Indian grouping as 12,34,567. The first group
// never starts with 0, so the comma in "0,125" is not a thousands separator.
const GROUPED = /^[+-]?[1-9](\d{0,2}(,\d{3})+|\d?(,\d\d)*,\d{3})(\.\d*)?(e[+-]?\d+)?$/i;

/** A cell as a finite decimal number, allowing thousands separators, or NaN. */
export function toNumber(cell) {
  const text = clean(cell);
  const plain = GROUPED.test(text) ? text.replaceAll(",", "") : text;
  if (!DECIMAL.test(plain)) return NaN;
  const value = Number(plain);
  return Number.isFinite(value) ? value : NaN;
}

// What R (NA), pandas (NaN, <NA>), databases (null, \N), Excel (#N/A and its
// other errors), Python (None) and hand-kept sheets ("?", "-", "missing") write
// for an empty cell. Matched whole, so "-5" and ".5" are still numbers.
const MISSING_MARKERS = new Set(["", "na", "n/a", "n.a.", "#n/a", "nan", "null", "none", "?", "-", ".",
  "<na>", "<null>", "\\n", "#value!", "#div/0!", "#ref!", "#num!", "nil", "missing", "unknown",
  "not available", "not applicable"]);

const isMissing = (cell) => MISSING_MARKERS.has(clean(cell).toLowerCase());

/* ---- offering and refusing a column --------------------------------- */

const SAMPLE_ROWS = 40;
// Of the sample: how much has to be numbers for a column to be offered. A
// mostly empty one would cost most of the rows if ticked.
const OFFER_SHARE = 0.5;
// Of all filled cells: how much has to be written another way before the
// column is refused. Below it those rows are simply left out, and counted.
const REFUSE_SHARE = 0.05;

// "0,5" or "1.234,56": the comma is the decimal point.
const DECIMAL_COMMA = /^[+-]?(\d+|\d{1,3}(\.\d{3})+),\d+(e[+-]?\d+)?$/i;
// "1.234.567": dots group the thousands.
const DOT_GROUPED = /^[+-]?\d{1,3}(\.\d{3}){2,}$/;

// Ways of writing numbers that reading cell by cell gets wrong. `twin` is a
// cell that reads as a number either way, so beside even one unreadable cell
// it would be read a thousand times too large or too small.
const MISREAD = [
  {
    reason: "uses decimal commas; save it with decimal points",
    unreadable: (text) => text.includes(",") && DECIMAL_COMMA.test(text) && !GROUPED.test(text),
    twin: /^[+-]?[1-9]\d{0,2},\d{3}$/,
  },
  {
    // "1.234,56" also says that the dot in "1.200" groups thousands.
    reason: "uses decimal commas; save it with decimal points",
    unreadable: (text) => text.includes(".") && text.includes(",") && DECIMAL_COMMA.test(text),
    twin: /^[+-]?[1-9]\d{0,2}\.\d{3}$/,
  },
  {
    reason: "groups thousands with dots; save it as plain numbers",
    unreadable: (text) => DOT_GROUPED.test(text),
    twin: /^[+-]?[1-9]\d{0,2}\.\d{3}$/,
  },
];

// A number with a currency sign, percent sign, accounting brackets, or spaces
// or apostrophes between thousands. These are not read, only recognised, so
// that such a column can say why it is left out.
function isDecorated(cell) {
  const text = clean(cell);
  const inner = text.startsWith("(") && text.endsWith(")") ? text.slice(1, -1) : text;
  const bare = inner.replace(/^(rs\.?|inr|usd|eur|gbp)|[$\u20ac\u00a3\u00a5\u20b9%'\u2019\s]/gi, "");
  return bare !== text && !Number.isNaN(toNumber(bare));
}

/* ---- ticking a column ----------------------------------------------- */

// Columns that are numeric but are labels, not measurements, start unticked:
// clustering on a row id or a postcode finds how the file was numbered. Names
// are split into words (snake_case, camelCase, "IDNumber", "S.No"), so that
// "userId" is an id but "paid", "valid" and "Lipid" are not. The last word
// names what a column holds: "pin" is a PIN code, "pin_count" a measure.
const ID_WORDS = new Set(["id", "uid", "uuid", "guid"]);
// Postcode and phone words, with the fewest digits such a code has.
const CODE_LENGTHS = new Map([["zip", 4], ["zipcode", 4], ["postcode", 4], ["postalcode", 4],
  ["pincode", 4], ["pin", 5], ["phone", 7], ["phonenumber", 7], ["mobile", 7], ["telephone", 7]]);
// A number after such a word is a second field ("zip5", "phone_2") or part of
// a measure's name ("mobile_2019", "iPhone 12"): this share of codes says which.
const CODE_SHARE = 0.9;
// "customer_no", "account_number", "No." and "IDNumber" number a row; a measure
// names what it counts last ("number_of_visits").
const NUMBER_WORDS = new Set(["no", "nr", "num", "number"]);
// A week or version number is ordered and spaced like a measure.
const ORDINAL_WORDS = new Set(["second", "minute", "hour", "day", "week", "month", "quarter", "year",
  "version", "ver", "release", "revision", "rev"]);
// A leading "id" names the column for the id before it says whose ("id_user"),
// unless the last word still names a measure ("id_count", "ID Score").
const MEASURE_WORDS = new Set(["count", "score", "weight", "total", "sum", "rate", "amount", "avg",
  "average", "mean"]);
const SERIAL_NUMBER = /^((s|sr|sl|serial|row|seq)(n|no|nr|num|number)|serial|seq|row)$/;
// A blank header, or pandas' "Unnamed: 0" and "Unnamed: 0.1" from to_csv().
const UNNAMED = /^(unnamed: ?\d+(\.\d+)?)?$/i;

function withoutTrailingDigits(word) {
  let end = word.length;
  while (end && word[end - 1] >= "0" && word[end - 1] <= "9") end -= 1;
  return word.slice(0, end);
}
const isDigits = (word) => withoutTrailingDigits(word) === "";

function readName(header) {
  const raw = header.trim();
  // "#" reads as "no", so "Cust#" numbers a row and "# of visits" counts.
  const words = raw.replace(/#/g, " no ")
    .replace(/([A-Z])([A-Z][a-z])/g, "$1 $2").replace(/([a-z\d])([A-Z])/g, "$1 $2")
    .toLowerCase().split(/[^a-z\d]+/).filter(Boolean);
  // The words with any numbering taken off the end.
  const stems = words.slice();
  while (stems.length && isDigits(stems.at(-1))) stems.pop();
  if (stems.length) stems.push(withoutTrailingDigits(stems.pop()));
  return {
    raw, words, stems,
    last: words.at(-1),
    numbered: stems.join(" ") !== words.join(" "),
    // The last word, alone and joined to the one before ("zip_code").
    endings: [stems.slice(-2).join(""), stems.at(-1)],
  };
}

// Any one of these marks a column as a label by its name alone.
const LABEL_NAMES = [
  ({ raw, words }) => UNNAMED.test(raw) || words.length === 0,
  // pandas' reset_index() writes "index"; "Index" or "price_index" is a score.
  ({ raw, words }) => raw === "index" || raw === "idx" || /^row (index|idx)$/.test(words.join(" ")),
  ({ words }) => SERIAL_NUMBER.test(words.join("")),
  ({ endings }) => endings.some((word) => ID_WORDS.has(word)),
  ({ endings, numbered }) => !numbered && endings.some((word) => CODE_LENGTHS.has(word)),
  ({ words, last }) => NUMBER_WORDS.has(last) && !ORDINAL_WORDS.has(words.at(-2)),
  ({ words, stems }) => ID_WORDS.has(words[0]) && !MEASURE_WORDS.has(stems.at(-1))
    && !words.some((w, i) => NUMBER_WORDS.has(w) && words[i + 1] === "of"),
];

// A numbered postcode or phone name is a label when its values are codes. Their
// length is counted as written, since "00601" is a code of five digits, less
// the ".0" some exports add. Zeros stand for no code at all.
function holdsCodes({ endings, numbered }, cells) {
  const length = CODE_LENGTHS.get(endings.find((word) => CODE_LENGTHS.has(word)));
  if (!numbered || !length) return false;
  const given = cells.filter((cell) => toNumber(cell) !== 0);
  const codes = given.filter((cell) => {
    const digits = clean(cell).replace(/^\+/, "").replace(/\.0*$/, "");
    return isDigits(digits) && digits.length >= length;
  });
  return codes.length > 0 && codes.length >= given.length * CODE_SHARE;
}

// All capitals "NO" is as likely nitric oxide as "number", so there the values
// decide: whole numbers that never repeat label their rows.
function distinctWholeNumbers(cells) {
  const values = cells.map(toNumber);
  return values.every(Number.isInteger) && new Set(values).size === values.length;
}

function startsTicked(header, cells) {
  const name = readName(header);
  if (name.raw === "NO") return !distinctWholeNumbers(cells);
  return !LABEL_NAMES.some((rule) => rule(name)) && !holdsCodes(name, cells);
}

/* ---- the columns ---------------------------------------------------- */

/**
 * The numeric columns of a parsed CSV, each marked with whether it should be
 * included by default. Blank cells and markers such as NA are missing values.
 * No list of markers is complete, so a column with other text among its
 * numbers is offered too, unticked, with that text, rather than disappearing.
 * A column whose numbers cannot be read as written is listed with the reason it
 * is `refused`.
 */
export function numericColumns(rows) {
  const [header, ...body] = rows;
  const sample = body.slice(0, SAMPLE_ROWS);
  const offers = (count) => count > 0 && count >= sample.length * OFFER_SHARE;
  return header.flatMap((name, index) => {
    const filled = sample.map((r) => r[index]).filter((cell) => !isMissing(cell));
    const text = filled.filter((cell) => Number.isNaN(toNumber(cell)));
    const numbers = filled.length - text.length;
    const column = { name: name.trim() || `column ${index + 1}`, index };
    const refuse = (refused) => [{ ...column, include: false, refused }];

    // The whole column, read once and only if it could be refused.
    let cells;
    for (const { reason, unreadable, twin } of MISREAD) {
      if (!offers(numbers + text.filter((cell) => unreadable(clean(cell))).length)) continue;
      // Every row, not only the sample.
      cells ??= body.map((r) => clean(r[index]));
      const bad = cells.filter(unreadable).length;
      if (bad && (bad >= cells.filter((c) => !isMissing(c)).length * REFUSE_SHARE
        || cells.some((c) => twin.test(c)))) return refuse(reason);
    }
    if (!offers(numbers)) {
      return offers(numbers + text.filter(isDecorated).length)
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
