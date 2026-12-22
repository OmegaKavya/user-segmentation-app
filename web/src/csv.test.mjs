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

test("row numbers written by spreadsheets and pandas start unticked", () => {
  const header = ["", "Unnamed: 0", "userId", "CustomerID", "S.No", "Sr. No.", "serial_number", "zip_code",
    "paid", "video", "valid", "kids", "amount"];
  const cols = numericColumns(table(header, (i) => String(i)));
  assert.deepStrictEqual(cols.map((c) => [c.name, c.include]), [
    ["column 1", false], ["Unnamed: 0", false], ["userId", false], ["CustomerID", false], ["S.No", false],
    ["Sr. No.", false], ["serial_number", false], ["zip_code", false],
    ["paid", true], ["video", true], ["valid", true], ["kids", true], ["amount", true],
  ]);
});

const ticks = (header) => numericColumns(table(header, (i) => String(i)))
  .map((c) => [c.name, c.include]);

test("row numbers, account numbers and contact columns start unticked", () => {
  const header = ["#", "No", "No.", "S/N", "Sno", "SrNo", "RowNumber", "Unnamed: 0.1", "index", "idx", "row_index",
    "IDNumber", "id_number", "customer_no", "account_number", "AccountNo", "roll_no", "emp_no",
    "order_number", "ticket_no", "UID", "uid", "user_uid", "mobile", "mobile_no", "telephone",
    "contact_number", "pin", "PIN"];
  assert.deepStrictEqual(ticks(header), header.map((name) => [name, false]));
});

test("a name that starts with id or uid is an id", () => {
  const header = ["id_user", "ID_Customer", "id-number", "Id User", "uid_device", "UID-Account"];
  assert.deepStrictEqual(ticks(header), header.map((name) => [name, false]));
});

test("a name that starts with id but ends in a measure is a measure", () => {
  const header = ["id_count", "ID Count", "uid_count", "ID Card Count", "ID Score", "id_score", "ID_Weight",
    "id_total", "IdAvg", "id_number_of_visits"];
  assert.deepStrictEqual(ticks(header), header.map((name) => [name, true]));
});

test("a week, month or version number is a measure, not a row label", () => {
  const header = ["Week Number", "Month Number", "week_num", "day_number", "Version Number", "WeekNo",
    "year_no", "Week #", "# of visits"];
  assert.deepStrictEqual(ticks(header), header.map((name) => [name, true]));
});

test("a bare row or sequence column, and a number written with #, is an id", () => {
  const header = ["Row", "row", "seq", "Seq", "SeqNo", "Cust#", "Item #", "Order#"];
  assert.deepStrictEqual(ticks(header), header.map((name) => [name, false]));
});

test("measures whose names contain an id-like word stay ticked", () => {
  const header = ["paid", "valid", "video", "grid", "solid", "android", "width", "bid", "kid_count",
    "isPaid", "amountPaid", "Lipid", "avgHumidity", "phone_minutes", "amount", "kids",
    "number_of_visits", "num_items", "pin_count", "price_index", "uv_index", "UVIndex", "gini_index",
    "happiness_index", "BodyMassIndex", "Index", "idle_time", "ideal_weight", "identity_score", "IdleTime",
    "idx_score", "uids_seen", "fluid_intake", "Idea Count"];
  assert.deepStrictEqual(ticks(header), header.map((name) => [name, true]));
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

test("a number after a postcode or phone word is judged by name and values together", () => {
  const small = (i) => String((i * 7) % 23), zip = (i) => String(500001 + i), phone = (i) => String(9812300000 + i);
  const cases = [
    [small, false, ["zip5", "ZIP4", "zip_5", "zip_code_2", "Phone2", "mobile_1", "pincode6"]],
    [zip, false, ["postcode_2011", "zip_10", "pin_3", "Pin 2"]],
    [phone, false, ["mobile_2019", "iPhone 12", "iPhone 5", "phone_number_10"]],
    [small, true, ["mobile_2019", "iPhone 12", "iPhone 5", "pin_3", "postcode_2011", "phone_10",
      "NO2", "no2", "pm25", "PM10", "co2", "score_2", "visits_7", "sensor1"]],
  ];
  for (const [cell, expected, names] of cases) {
    const got = numericColumns(table(names, cell)).map((c) => [c.name, c.include]);
    assert.deepStrictEqual(got, names.map((name) => [name, expected]));
  }
});

test("an all capitals NO is ticked only when its values repeat or have decimals", () => {
  const cases = [
    ["decimal readings", (i) => String((i * 7) % 23 + 0.4), true],
    ["repeating whole readings", (i) => String((i * 7) % 23), true],
    ["distinct decimals", (i) => String(i + 0.5), true],
    ["row numbers", (i) => String(i + 1), false],
    ["row numbers with a gap", (i) => String(i + (i > 5 ? 2 : 1)), false],
    ["row numbers re-sorted", (i) => String((i * 7) % 60 + 1), false],
    ["customer numbers", (i) => String((i * 7919) % 100000), false],
  ];
  for (const [label, cell, expected] of cases) {
    const [column] = numericColumns(table(["NO", "x"], (i, c) => (c ? String(i) : cell(i))));
    assert.strictEqual(column.include, expected, label);
  }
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

test("a column written with decimal commas is refused with the reason, not misread", () => {
  const reason = "uses decimal commas; save it with decimal points";
  const cases = [
    ["every cell", () => "0,5"],
    ["three places after a zero", () => "0,125"],
    ["mixed with cells that look like thousands", (i) => (i % 3 ? "1,250" : "1,5")],
    ["only after the sampled rows", (i) => (i === 55 ? "2,75" : String(i))],
    ["with dots for thousands", (i) => `1.${200 + i},50`],
  ];
  for (const [label, cell] of cases) {
    const rows = table(["a", "b"], (i, c) => (c ? cell(i) : String(i)));
    const [, column] = numericColumns(rows);
    assert.deepStrictEqual([column.include, column.refused], [false, reason], label);
  }
  for (const cell of ["1,250", "1,23,456", "12.5"]) {
    const [, column] = numericColumns(table(["a", "b"], (i, c) => (c ? cell : String(i))));
    assert.strictEqual(column.refused, undefined, cell);
  }
});

test("common ways of writing numbers are read, or the column says why not", () => {
  assert.strictEqual(toNumber("\u22125.5"), -5.5);
  assert.strictEqual(toNumber("\u22121,200"), -1200);
  const second = (cell) => numericColumns(table(["a", "b"], (i, c) => (c ? cell(i) : String(i))))[1];
  const symbols = /symbols or spaces/, dots = /dots/;
  const refused = [
    [symbols, ["45%", "12.5 %", "$1,200", "\u20b91,23,456", "Rs. 450", "INR 450", "\u20ac12", "(1,200)",
      "-$5", "1 200", "1\u00a0200", "1'200"]],
    [dots, ["1.234.567", "12.345.678"]],
  ];
  for (const [reason, cells] of refused) {
    for (const cell of cells) assert.match(second(() => cell)?.refused ?? "", reason, cell);
  }
  // One such cell among dot grouped thousands, far below the sampled rows.
  assert.match(second((i) => (i === 50 ? "1.234.567" : "1.200")).refused, dots);
  // Among mostly plain numbers a decorated cell is just other text.
  assert.deepStrictEqual(second((i) => (i === 3 ? "45%" : String(i))), { name: "b", index: 1, include: false, text: "45%" });
  for (const cell of ["red", "2024-01-05", "12:30", "A12", "(none)"]) assert.strictEqual(second(() => cell), undefined, cell);
});
