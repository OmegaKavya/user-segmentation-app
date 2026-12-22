import test from "node:test";
import assert from "node:assert";
import { parseCsv, toNumber, numericColumns, matrix, uploadSizeError, MAX_UPLOAD_BYTES } from "./csv.js";

test("quoted fields keep their commas, quotes and newlines", () => {
  const rows = parseCsv('a,b,c\n"1,200",2,"say ""hi""\nthere"\r\n3,4,5\n');
  assert.deepStrictEqual(rows, [["a", "b", "c"], ["1,200", "2", 'say "hi"\nthere'], ["3", "4", "5"]]);
});

test("a byte order mark and blank lines are ignored", () => {
  assert.deepStrictEqual(parseCsv("﻿x,y\n\n1,2\n"), [["x", "y"], ["1", "2"]]);
});

test("thousands separators are numbers; text is not", () => {
  assert.strictEqual(toNumber("1,200"), 1200);
  assert.strictEqual(toNumber(" 3.5 "), 3.5);
  assert.ok(Number.isNaN(toNumber("abc")));
  assert.ok(Number.isNaN(toNumber("")));
});

test("identifier-like columns are found but left out by default", () => {
  const rows = parseCsv("user_id,age,income,zip,name\n1,30,\"1,000\",500001,a\n2,40,2000,500002,b\n");
  const cols = numericColumns(rows);
  assert.deepStrictEqual(cols.map((c) => [c.name, c.include]),
    [["user_id", false], ["age", true], ["income", true], ["zip", false]]);
  assert.deepStrictEqual(matrix(rows, cols.filter((c) => c.include)), [[30, 1000], [40, 2000]]);
});

test("an unclosed quote is an error that names its line, not one giant cell", () => {
  assert.throws(() => parseCsv('a,b\n1,2\n"3,4\n5,6\n'), /quote opened on line 3 is never closed/);
});

test("only finite decimal numbers count, not hex, binary, octal or Infinity", () => {
  for (const cell of ["0x1A", "0b101", "0o17", "Infinity", "-Infinity", "1e999", "1_000"]) {
    assert.ok(Number.isNaN(toNumber(cell)), cell);
  }
  assert.strictEqual(toNumber("1e3"), 1000);
  assert.strictEqual(toNumber("-2.5E-2"), -0.025);
  assert.strictEqual(toNumber("+.5"), 0.5);
  assert.strictEqual(toNumber("5."), 5);
  const rows = [["h", "x"], ...Array.from({ length: 10 }, (_, i) => [`0x${i + 10}`, String(i)])];
  assert.deepStrictEqual(numericColumns(rows).map((c) => c.name), ["x"]);
});

const table = (header, cell, n = 60) =>
  [header, ...Array.from({ length: n }, (_, i) => header.map((_, c) => cell(i, c)))];

test("a blank cell is a missing value, not text, and its row is left out", () => {
  const rows = table(["a", "b", "c"], (i, c) => (c === 1 && i === 3 ? " " : String((i * (c + 2)) % 7)));
  assert.deepStrictEqual(numericColumns(rows).map((c) => c.name), ["a", "b", "c"]);
  assert.strictEqual(matrix(rows, numericColumns(rows)).length, 59);
});

test("a column that is mostly blank is not offered", () => {
  const rows = table(["a", "sparse"], (i, c) => (c === 1 && i % 3 !== 0 ? "" : String(i)));
  assert.deepStrictEqual(numericColumns(rows).map((c) => c.name), ["a"]);
});

test("uploads above the size cap are refused before they are read", () => {
  assert.strictEqual(uploadSizeError(MAX_UPLOAD_BYTES), null);
  assert.match(uploadSizeError(100 * 1024 * 1024), /^That file is 100 MB\..* capped at 20 MB /);
});

test("a file just over the cap reads as over it, not as the cap itself", () => {
  const kb = 1024;
  for (const [bytes, shown] of [[MAX_UPLOAD_BYTES + 1, "20.1"], [MAX_UPLOAD_BYTES + 400 * kb, "20.4"],
    [MAX_UPLOAD_BYTES + 460 * kb, "20.5"], [MAX_UPLOAD_BYTES + 1024 * kb - 1, "21"]]) {
    assert.ok(uploadSizeError(bytes).startsWith(`That file is ${shown} MB.`), `${bytes}: ${uploadSizeError(bytes)}`);
  }
});

test("NA, NaN, null, #N/A, None, n.a., ?, - and . are missing values like a blank, not text", () => {
  for (const marker of ["NA", "N/A", "NaN", "nan", "null", "NULL", "?", "-", " na ", "#N/A", "None", "n.a.",
    "N.A.", ".", "missing", "Missing", "nil", "unknown", "Not Available", "not applicable", "<NA>", "<null>",
    "\\N", "#VALUE!", "#DIV/0!", "#REF!", "#NUM!"]) {
    const rows = table(["a", "b"], (i, c) => (c === 1 && i === 5 ? marker : String(i - c * 10)));
    const cols = numericColumns(rows);
    assert.deepStrictEqual(cols.map((c) => c.name), ["a", "b"], marker);
    const m = matrix(rows, cols);
    assert.strictEqual(m.length, 59, marker);
    assert.strictEqual(cols[1].include, true, marker);
    assert.ok(!m.some(([a]) => a === 5), marker);
  }
});

test("a lone - is missing but -5 is a number", () => {
  assert.strictEqual(toNumber("-5"), -5);
  assert.ok(Number.isNaN(toNumber("-")));
  const rows = [["x", "y"], ...Array.from({ length: 10 }, (_, i) => [i === 2 ? "-" : `-${i + 1}`, String(i)])];
  const cols = numericColumns(rows);
  assert.deepStrictEqual(cols.map((c) => c.name), ["x", "y"]);
  assert.deepStrictEqual(matrix(rows, cols).map(([x]) => x), [-1, -2, -4, -5, -6, -7, -8, -9, -10]);
});

test("a lone . is missing but .5 is a number", () => {
  assert.strictEqual(toNumber(".5"), 0.5);
  assert.ok(Number.isNaN(toNumber(".")));
  const rows = [["x", "y"], ...Array.from({ length: 10 }, (_, i) => [i === 2 ? "." : `.${i + 1}`, String(i)])];
  const cols = numericColumns(rows);
  assert.deepStrictEqual(cols.map((c) => c.name), ["x", "y"]);
  assert.deepStrictEqual(matrix(rows, cols).map(([x]) => x), [0.1, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.1]);
});

test("other text among numbers leaves a column offered but unticked, naming the text", () => {
  const rows = table(["a", "b", "label"], (i, c) => {
    if (c === 2) return "red";
    return c === 1 && i === 5 ? "none of it" : String(i);
  });
  const cols = numericColumns(rows);
  assert.deepStrictEqual(cols.map(({ name, include, text }) => [name, include, text]),
    [["a", true, undefined], ["b", false, "none of it"]]);
  assert.strictEqual(matrix(rows, cols).length, 59);
});

test("no header or cell makes the parsing patterns backtrack", () => {
  const n = 50000;
  const hostile = ["1".repeat(n) + ",x", "1.000".repeat(n / 5) + "x", "1.000".repeat(n / 5) + ",x",
    "$".repeat(n) + "x", "(".repeat(n), "1".repeat(n) + "x", "a" + "1".repeat(n) + "x", "A".repeat(n), "A".repeat(n) + "1",
    "a 1".repeat(n / 3) + "x", "# ".repeat(n / 2), "1,".repeat(n / 2) + "x", "1,000".repeat(n / 5) + "x",
    " ".repeat(n) + "x", "unnamed: " + "1".repeat(n) + "x", "." + "1".repeat(n) + "x"];
  for (const text of hostile) {
    const start = performance.now();
    numericColumns(table([text, "b"], (i) => String(i)));
    numericColumns([["a", "b"], ["1", text], ["2", "3"]]);
    toNumber(text);
    assert.ok(performance.now() - start < 500, `${text.slice(0, 12)}... (${text.length} characters)`);
  }
});

test("thousands separators are read in western and Indian grouping, and nowhere else", () => {
  const cases = [
    ["1,200", 1200], ["12,345,678", 12345678], ["-1,200.50", -1200.5], ["+45,000", 45000],
    ["1,23,456", 123456], ["12,34,567", 1234567], ["1,00,00,000", 10000000], ["-2,50,000.75", -250000.75],
    ["0,125", NaN], ["0,5", NaN], ["00,125", NaN], ["-0,125", NaN], ["1,5", NaN], ["12,34", NaN],
    ["1234,567", NaN], ["1,2,345", NaN], ["123,45,678", NaN], ["1,,000", NaN], [",100", NaN], ["100,", NaN],
  ];
  for (const [cell, expected] of cases) assert.strictEqual(toNumber(cell), expected, cell);
});

test("a true minus sign is read as one", () => {
  assert.strictEqual(toNumber("\u22125.5"), -5.5);
  assert.strictEqual(toNumber("\u22121,200"), -1200);
});

// What the page does with a column: "on" ticked, "off" unticked, "text"
// unticked for other text, "refused" with a reason, "hidden" not offered.
function outcome(header, cell, n) {
  const rows = [[header, "other"], ...Array.from({ length: n }, (_, i) => [cell(i), String(i % 7)])];
  const column = numericColumns(rows).find((c) => c.index === 0);
  if (!column) return "hidden";
  if (column.refused) return "refused";
  if (column.text !== undefined) return "text";
  return column.include ? "on" : "off";
}

const values = {
  rowNumbers: (i) => String(i + 1),
  counts: (i) => String((i * 7) % 23),
  decimals: (i) => String((i * 7) % 23 + 0.4),
  zips: (i) => String(500001 + i),
  zipsAsFloats: (i) => `${500001 + i}.0`,
  phones: (i) => String(9812300000 + i),
  phonesWithPlaceholder: (i) => (i === 3 ? "0" : String(9812300000 + i)),
  // Leading zeros, which reading them as numbers would drop.
  zipsWithZeros: (i) => String(601 + i).padStart(5, "0"),
  phonesOftenZero: (i) => (i % 5 ? String(9812300000 + i) : "0"),
  gappedNumbers: (i) => String(i + (i > 5 ? 2 : 1)),
  shuffledNumbers: (i) => String((i * 7) % 60 + 1),
  customerNumbers: (i) => String((i * 7919) % 100000),
};

const names = (list) => list.split(" | ");

const POLICY = [
  // Row numbers, ids and serials, by name whatever the values.
  ["off", names(" | Unnamed: 0 | Unnamed: 0.1 | # | No | No. | S/N | Sno | S.No | Sr. No. | SrNo | serial_number"), "rowNumbers"],
  ["off", names("RowNumber | index | idx | row_index | Row | row | seq | Seq | SeqNo | Cust# | Item # | Order#"), "rowNumbers"],
  ["off", names("userId | CustomerID | user_id | id_user | ID_Customer | id-number | Id User | uid_device | UID-Account"), "counts"],
  ["off", names("UID | uid | user_uid | id2 | uid1 | userId2 | user_id_2 | guid_3 | uuid2 | IDNumber | id_number"), "counts"],
  ["off", names("customer_no | account_number | AccountNo | roll_no | emp_no | order_number | ticket_no"), "counts"],
  // Postcodes and phones by name alone when the name is not numbered.
  ["off", names("zip | zip_code | postcode | pin | PIN | mobile | mobile_no | telephone | contact_number"), "counts"],
  // Numbered names: the values say whether they are codes.
  ["off", names("zip5 | ZIP4 | zip_5 | zip_code_2 | pincode6 | postcode_2011 | pin_3 | Pin 2"), "zips"],
  ["off", names("zip5 | postcode_2011"), "zipsAsFloats"],
  ["off", names("phone2 | Phone2 | mobile_1 | phone_10 | phone_number_10"), "phones"],
  ["off", names("phone_10 | mobile_2"), "phonesWithPlaceholder"],
  ["off", names("zip5 | zip_code_2"), "zipsWithZeros"],
  ["off", names("phone2 | mobile_2"), "phonesOftenZero"],
  ["on", names("phone_10 | pin_3"), () => "0"],
  ["on", names("mobile_2019 | iPhone 12 | iPhone 5 | pin_3 | postcode_2011 | phone_10 | zip_10"), "counts"],
  // All capitals NO.
  ["on", ["NO"], "decimals"],
  ["on", ["NO"], "counts"],
  ["off", ["NO"], "rowNumbers"],
  ["off", ["NO"], "gappedNumbers"],
  ["off", ["NO"], "shuffledNumbers"],
  ["off", ["NO"], "customerNumbers"],
  // Measures that look a little like labels.
  ["on", names("NO2 | no2 | pm25 | PM10 | co2 | score_2 | visits_7 | sensor1 | covid_19"), "counts"],
  ["on", names("paid | valid | video | grid | solid | android | width | bid | kids | amount | kid_count"), "counts"],
  ["on", names("isPaid | amountPaid | Lipid | avgHumidity | phone_minutes | number_of_visits | num_items"), "counts"],
  ["on", names("pin_count | price_index | uv_index | UVIndex | gini_index | happiness_index | BodyMassIndex"), "counts"],
  ["on", names("Index | idle_time | ideal_weight | identity_score | IdleTime | idx_score | uids_seen | fluid_intake"), "counts"],
  ["on", names("Idea Count | id_count | ID Count | uid_count | ID Card Count | ID Score | id_score | id_score_2"), "counts"],
  ["on", names("ID_Weight | id_total | IdAvg | id_number_of_visits"), "counts"],
  ["on", names("Week Number | Month Number | week_num | day_number | Version Number | WeekNo | year_no | Week # | # of visits"), "counts"],
  // Numbers as written.
  ["on", ["income"], (i) => (i % 2 ? "1,23,456" : "45,000")],
  ["on", ["delta"], (i) => `\u2212${(i % 9) + 1}`],
  // Written so that reading would change values: every one, a few beside
  // cells that read either way, or enough of them.
  ["refused", ["price"], () => "0,5"],
  ["refused", ["price"], () => "0,125"],
  ["refused", ["price"], (i) => (i % 2 ? "\u22123,5" : "\u22121,250")],
  ["refused", ["price"], (i) => (i === 55 ? "2,75" : "1,250")],
  ["refused", ["price"], (i) => (i % 10 === 9 ? "2,75" : String(i))],
  ["refused", ["price"], (i) => `1.${200 + i},50`],
  ["refused", ["price"], () => "1.234.567"],
  ["refused", ["price"], () => "\u22121.234.567"],
  ["refused", ["price"], (i) => (i === 50 ? "1.234.567" : "1.200")],
  ["refused", ["price"], (i) => (i % 50 === 45 ? "1.250,50" : i % 2 ? "1.200" : "850"), 1000],
  // A stray one among plain numbers only costs its own row.
  ["on", ["price"], (i) => (i === 5000 ? "3,5" : String(i % 90)), 10000],
  ["on", ["price"], (i) => (i === 5000 ? "1.234.567" : String(i % 90 + 0.5)), 10000],
  ["text", ["price"], (i) => (i === 3 ? "3,5" : String(i))],
  ["text", ["price"], (i) => (i === 3 ? "45%" : String(i))],
  ["text", ["price"], (i) => (i === 3 ? "none of it" : String(i))],
  // Symbols and spacing are not read, and say so.
  ...["45%", "12.5 %", "$1,200", "\u20b91,23,456", "Rs. 450", "INR 450", "\u20ac12", "(1,200)", "-$5", "1 200",
    "1\u00a0200", "1'200"].map((cell) => ["refused", ["price"], () => cell]),
  // Not numbers at all, or too few of them.
  ...["red", "2024-01-05", "12:30", "A12", "(none)"].map((cell) => ["hidden", ["label"], () => cell]),
  ["hidden", ["sparse"], (i) => (i % 3 ? "" : String(i))],
];

test("the column policy: how each realistic header and its values are treated", () => {
  const wrong = [];
  for (const [expected, headers, kind, n = 60] of POLICY) {
    const cell = typeof kind === "string" ? values[kind] : kind;
    for (const header of headers) {
      const got = outcome(header, cell, n);
      if (got !== expected) wrong.push(`${JSON.stringify(header)} with ${typeof kind === "string" ? kind : cell}: ${got}, not ${expected}`);
    }
  }
  assert.deepStrictEqual(wrong, []);
});
