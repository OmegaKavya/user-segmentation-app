import React, { useCallback, useEffect, useRef, useState } from "react";
import { uploadSizeError } from "../csv.js";
import { createUploads } from "../upload.js";
import Panel from "./Panel.jsx";
import Chart from "./Chart.jsx";
import Verdict from "./Verdict.jsx";
import { Gap, Stability, Algorithms, Synthesis } from "./Evidence.jsx";
import "./Lab.css";

const KS = [2, 3, 4, 5, 6, 7, 8];
const REPEATS = 30;

// Measured by scripts/compare_sampled.py.
const PERMUTATION_DIFFERENCE = "On three generated sets of 10,000 rows, the sample chose the same k and "
  + "gave the same answer as all rows, with the best silhouette within 0.012. The p value matched "
  + "on the two sets with groups, and was 0.97 against 0.74 on noise.";
// The 22 set figure is from scripts/compare_gap.py.
const EVIDENCE_DIFFERENCE = "Against all rows, on five datasets of 900 to 10,000 rows, the gap statistic "
  + "chose the same k, the best stability score moved by at most 0.07 and each algorithm's best silhouette "
  + "by at most 0.03. But on one set of 10,000 rows in three groups k-means peaked at 2 instead of 3, and "
  + "on the two sets without clear groups the peak k moved as well. Over 22 generated sets of 10,000 rows, "
  + "the gap statistic chose the same k as all rows in 17.";

const STAGE_LABEL = {
  permutation: "the permutation test",
  gap: "the gap statistic",
  algorithms: "three clustering algorithms",
  stability: "bootstrap stability",
};

export default function Lab({ datasets, missing }) {
  const [key, setKey] = useState("ads");
  // The uploaded file's numeric columns and which of them are in play. The
  // rows stay in the CSV worker, which prepares them again on every tick, so
  // changing the selection re-runs the tests on it.
  const [upload, setUpload] = useState(null);
  const [custom, setCustom] = useState(null);
  const [reading, setReading] = useState(false);
  const [state, setState] = useState({ status: "idle" });
  // Kept apart from the run's state: a run still in progress would otherwise
  // overwrite a rejected upload's message with its next progress report.
  const [uploadError, setUploadError] = useState(null);
  const workerRef = useRef(null);
  const ask = useCsvWorker();
  const [uploads] = useState(() => createUploads(ask));

  // Only once the page has switched: a read can still be abandoned after it
  // finishes, and the file on screen is needed until then.
  useEffect(() => {
    if (upload) uploads.adopt(upload.stored).catch(() => {});
  }, [upload, uploads]);

  useEffect(() => {
    if (!upload) return undefined;
    const chosen = upload.columns.filter((c) => c.include);
    if (chosen.length < 2) { setCustom({ upload, error: "Choose at least two columns." }); return undefined; }
    let live = true;
    ask({ chosen: chosen.map((c) => c.index), stored: upload.stored }).then(({ kept, skipped, prepared }) => {
      if (!live) return;
      setCustom(prepared ? {
        upload,
        title: upload.name,
        note: `${kept} rows, ${chosen.length} numeric columns, standardised.`
          + (skipped ? ` Rows left out for a missing or non-numeric cell in a chosen column: ${skipped}.` : ""),
        prepared,
      } : { upload, error: "Needs at least 30 rows complete in the chosen columns." });
    }).catch((error) => { if (live) setCustom({ upload, error: error.message }); });
    return () => { live = false; };
  }, [upload, ask]);

  // Anything prepared for an earlier selection is out of date.
  const current = custom && custom.upload === upload ? custom : null;
  const usable = current && !current.error ? current : null;
  const active = key === "custom" ? usable : datasets?.[key];

  const stop = useCallback(() => {
    workerRef.current?.terminate();
    workerRef.current = null;
  }, []);

  const run = useCallback((data) => {
    stop();
    const worker = new Worker(new URL("../worker.js", import.meta.url), { type: "module" });
    workerRef.current = worker;
    setState({ status: "running", stage: "permutation" });
    // Each test reports as it finishes, so the page fills in rather than
    // waiting on the slowest one.
    worker.onmessage = (event) => {
      // A message already queued when this worker was replaced or stopped
      // belongs to a selection that is no longer on screen.
      if (workerRef.current !== worker) return;
      const m = event.data;
      setState((s) => {
        switch (m.type) {
          case "stage": return { ...s, status: "running", stage: m.stage, sampled: m.sampled, progress: null };
          case "progress": return { ...s, progress: { done: m.done, total: m.total } };
          case "permutation": return { ...s, status: "running", permutation: m.result };
          case "gap": return { ...s, gap: m.result };
          case "algorithms": return { ...s, algorithms: m.result };
          case "stability": return { ...s, stability: m.result };
          case "done": return { ...s, status: "done" };
          case "error": return { status: "failed", message: m.message };
          default: return s;
        }
      });
    };
    // A script that fails to load never posts, which would leave the page
    // running for good.
    worker.onerror = () => {
      if (workerRef.current !== worker) return;
      setState({ status: "failed", message: "The tests could not start. Reload the page and try again." });
    };
    worker.postMessage({ X: data.X, prepared: data.prepared, ks: KS, repeats: REPEATS });
  }, [stop]);

  useEffect(() => {
    if (active) { run(active); return; }
    // With no valid selection, a verdict still on screen or still arriving
    // would describe columns the user has just changed.
    stop();
    setState({ status: "idle" });
  }, [active, run, stop]);
  useEffect(() => stop, [stop]);

  const pick = (next) => {
    uploads.cancel();
    setReading(false);
    setUploadError(null);
    setKey(next);
  };

  const onFile = async (file) => {
    if (!file) return;
    uploads.cancel();
    setReading(false);
    setUploadError(uploadSizeError(file.size));
    if (uploadSizeError(file.size)) return;
    setReading(true);
    try {
      const read = await uploads.read(file);
      // A later choice owns the page's state now.
      if (!read) return;
      setUpload({ name: file.name, ...read });
      setKey("custom");
      setReading(false);
    } catch (error) {
      setUploadError(error.message);
      setReading(false);
    }
  };

  const toggleColumn = (index) => setUpload((u) => ({
    ...u,
    columns: u.columns.map((c) => (c.index === index ? { ...c, include: !c.include } : c)),
  }));

  return (
    <Panel className="lab" aria-labelledby="lab-heading">
      <h2 id="lab-heading">Test a dataset</h2>
      <p className="note">
        k-means is run for every k from {KS[0]} to {KS[KS.length - 1]}, then again
        on {REPEATS} copies of the data with each column shuffled independently. The shuffle keeps
        every column's own distribution and destroys only the relationships
        between them, which is exactly the thing clustering claims to find.
      </p>

      <div className="lab-picks">
        {datasets && Object.entries(datasets).map(([id, d]) => (
          <button key={id} type="button" className={`pick${key === id ? " on" : ""}`}
            aria-pressed={key === id} onClick={() => pick(id)}>{d.title}</button>
        ))}
        {upload && (
          <button type="button" className={`pick file${key === "custom" ? " on" : ""}`}
            aria-pressed={key === "custom"} title={upload.name}
            onClick={() => pick("custom")}>{upload.name}</button>
        )}
        <label className="pick upload">
          Upload a CSV
          <input type="file" accept=".csv,text/csv"
            onChange={(e) => { onFile(e.target.files?.[0]); e.target.value = ""; }} />
        </label>
      </div>
      {missing && (
        <p className="lab-error" role="alert">
          The built-in datasets did not load. Reload the page to try again, or upload a CSV.
        </p>
      )}
      {reading && <p className="lab-running" role="status">Reading the file</p>}
      {key === "custom" && upload && !current && !reading && (
        <p className="lab-running" role="status">Preparing the rows</p>
      )}
      {uploadError && <p className="lab-error" role="alert">{uploadError}</p>}

      {key === "custom" && upload && (
        <fieldset className="lab-columns">
          <legend>Columns to cluster on</legend>
          <div className="lab-column-list">
            {upload.columns.map((c) => (
              <label key={c.index} className="lab-column">
                <input type="checkbox" checked={c.include} disabled={Boolean(c.refused)}
                  onChange={() => toggleColumn(c.index)} />
                {c.name}
                {c.text !== undefined && <span className="lab-column-text">has "{c.text.slice(0, 20)}"</span>}
                {c.refused && <span className="lab-column-text">left out: {c.refused}</span>}
              </label>
            ))}
          </div>
          <p className="lab-columns-note">
            Columns that look like row numbers, ids, postcodes or phone numbers start unticked:
            they are labels, and clustering on them finds how the file was numbered.
            {upload.columns.some((c) => c.text !== undefined)
              && " So do columns with text among their numbers: tick one and the rows with text in it are left out."}
          </p>
        </fieldset>
      )}
      {key === "custom" && current?.error && <p className="lab-error" role="alert">{current.error}</p>}

      {active && (
        <p className="lab-about">
          {active.note}
          {state.sampled?.permutation && ` The permutation test runs on a random ${state.sampled.permutation} of these rows to keep the run short. ${PERMUTATION_DIFFERENCE}`}
        </p>
      )}

      {state.status === "running" && <Progress stage={state.stage} progress={state.progress} />}

      {state.status === "failed" && <p className="lab-error" role="alert">{state.message}</p>}

      {state.permutation && (
        <>
          <Verdict result={state.permutation} />
          <Chart results={state.permutation.perK} />

          <h3 className="lab-sub">Three more lines of evidence</h3>
          <p className="lab-sub-note">
            The test above compares against a null with no structure. These ask
            different questions, so agreement between them means more than any
            one of them alone.
            {state.sampled?.evidence && ` To keep the run short these use a sample of ${state.sampled.evidence} points, and the gap statistic ${state.sampled.gap ? `one of ${state.sampled.gap}` : "every row"}. A sample can answer differently. ${EVIDENCE_DIFFERENCE}`}
          </p>
          <div className="evidence-grid">
            <Gap gap={state.gap} />
            <Stability stability={state.stability} />
            <Algorithms algorithms={state.algorithms} />
          </div>
          <Synthesis
            permutation={state.permutation}
            gap={state.gap}
            stability={state.stability}
            algorithms={state.algorithms}
          />
        </>
      )}
    </Panel>
  );
}

function Progress({ stage, progress }) {
  const stages = Object.keys(STAGE_LABEL);
  const { done = 0, total = 0 } = progress ?? {};
  const overall = (stages.indexOf(stage) + (total ? done / total : 0)) / stages.length;
  return (
    <div className="lab-progress">
      <div className="bar" role="progressbar" aria-label="Tests run" aria-valuemin={0} aria-valuemax={100}
        aria-valuenow={Math.round(overall * 100)}>
        <span style={{ width: `${overall * 100}%` }} />
      </div>
      <p>
        <span role="status">Running {STAGE_LABEL[stage]}</span>
        {total > 0 && `, ${done} of ${total} steps done`}
      </p>
    </div>
  );
}

/** One CSV worker for the life of the page; each request resolves with its reply. */
function useCsvWorker() {
  const ref = useRef(null);
  useEffect(() => () => { ref.current?.worker.terminate(); ref.current = null; }, []);
  return useCallback((message) => {
    if (!ref.current) {
      const worker = new Worker(new URL("../csv-worker.js", import.meta.url), { type: "module" });
      const pending = new Map();
      worker.onmessage = ({ data }) => {
        const job = pending.get(data.id);
        pending.delete(data.id);
        if (data.error) job?.reject(new Error(data.error));
        else job?.resolve(data);
      };
      worker.onerror = () => {
        for (const job of pending.values()) job.reject(new Error("The file could not be read. Reload the page and try again."));
        pending.clear();
        worker.terminate();
        ref.current = null;
      };
      ref.current = { worker, pending, id: 0 };
    }
    const { worker, pending } = ref.current;
    const id = ++ref.current.id;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      worker.postMessage({ ...message, id });
    });
  }, []);
}
