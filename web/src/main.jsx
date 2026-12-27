import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { ArrowLeft, ImagePlus, Search, X } from "lucide-react";
import "@fontsource-variable/schibsted-grotesk/wght.css";
import "./styles.css";
import { DESCRIPTORS, EXTENSION_MODE, MODES, count, readable } from "./format.js";
import { ModeGlyph, Photo } from "./visuals.jsx";
import { DetailDialog, QueryPanel, ResultGroup } from "./results.jsx";
import { Evaluation } from "./evaluation.jsx";

const API = "";
const MAXIMUM_K = 30;

function App() {
  const inputRef = useRef(null);
  const workspaceRef = useRef(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [mode, setMode] = useState("color");
  const [descriptor, setDescriptor] = useState("fourier");
  const [topK, setTopK] = useState(6);
  const [outcomes, setOutcomes] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [detail, setDetail] = useState(null);
  const [traced, setTraced] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [dataset, setDataset] = useState(null);
  const [samples, setSamples] = useState([]);
  const [report, setReport] = useState(null);
  const [cacheStatus, setCacheStatus] = useState("");

  const modes = dataset?.extensions_enabled ? { ...MODES, semantic: EXTENSION_MODE } : MODES;
  const showingResults = loading || outcomes.length > 0;

  useEffect(() => {
    const load = async (path, apply) => {
      try {
        const response = await fetch(`${API}${path}`);
        const data = await response.json();
        if (response.ok) apply(data);
        else if (path === "/api/dataset") setError(data.detail);
      } catch {
        if (path === "/api/dataset") {
          setError("The search server is not responding. Start the API, then reload the page.");
        }
      }
    };
    load("/api/dataset", setDataset);
    load("/api/samples", (data) => setSamples(data.samples));
    load("/api/evaluation", setReport);
  }, []);

  useEffect(() => {
    let timer;
    const poll = async () => {
      try {
        const data = await (await fetch(`${API}/api/status`)).json();
        setCacheStatus(data.cache);
        if (data.cache === "idle" || data.cache === "preparing") timer = setTimeout(poll, 1500);
      } catch {
        /* The dataset request already reports an unreachable server. */
      }
    };
    poll();
    return () => clearTimeout(timer);
  }, []);

  function selectFile(selected) {
    if (!selected) return;
    if (!["image/jpeg", "image/png"].includes(selected.type)) {
      setError("Please choose a JPG, JPEG or PNG image.");
      return;
    }
    if (preview) URL.revokeObjectURL(preview);
    setError("");
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setOutcomes([]);
  }

  async function selectSample(sample) {
    try {
      const response = await fetch(sample.url);
      if (!response.ok) throw new Error();
      const blob = await response.blob();
      selectFile(new File([blob], sample.filename, { type: blob.type }));
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch {
      setError("This example image could not be loaded.");
    }
  }

  function clearFile() {
    if (preview) URL.revokeObjectURL(preview);
    if (inputRef.current) inputRef.current.value = "";
    setFile(null);
    setPreview("");
    setOutcomes([]);
    setError("");
  }

  function rejectUnreadable() {
    clearFile();
    setError("This image cannot be read. Choose a valid JPG, JPEG or PNG image.");
  }

  async function runSearch(searchMode) {
    const form = new FormData();
    form.append("image", file);
    form.append("mode", searchMode);
    form.append("top_k", String(topK));
    form.append("shape_descriptor", descriptor);
    try {
      const response = await fetch(`${API}/api/search`, { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) {
        const message = typeof data.detail === "string" ? data.detail : "The search failed.";
        return { mode: searchMode, error: message };
      }
      return { mode: searchMode, data };
    } catch {
      return { mode: searchMode, error: "The search server is not responding." };
    }
  }

  async function search() {
    if (!file) {
      setError("Select a query image first.");
      return;
    }
    setLoading(true);
    setError("");
    setOutcomes([]);
    // One search at a time keeps the displayed execution times comparable.
    const next = [];
    for (const searchMode of modes[mode].runs) next.push(await runSearch(searchMode));
    setOutcomes(next);
    setLoading(false);
    if (window.matchMedia("(max-width: 860px)").matches) {
      workspaceRef.current?.scrollIntoView({ behavior: "smooth" });
    } else {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  const successful = outcomes.filter((outcome) => outcome.data);
  const queryExplanation = successful[0]?.data.query_explanation;
  const hasShape = successful.some((outcome) => outcome.mode === "shape");
  const shared =
    successful.length === 2
      ? successful[0].data.results.filter((item) =>
          successful[1].data.results.some((other) => other.image_id === item.image_id)).length
      : null;
  const usesShape = modes[mode].runs.includes("shape");

  const picker = (
    <div
      className={`upload-zone ${preview ? "has-image" : ""} ${dragging ? "is-dragging" : ""}`}
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        selectFile(event.dataTransfer.files?.[0]);
      }}
    >
      <button type="button" className="upload-button" onClick={() => inputRef.current?.click()}>
        {preview ? (
          <>
            <Photo src={preview} alt="Query image" onError={rejectUnreadable} />
            <span className="upload-text"><strong>{file.name}</strong><span>Change image</span></span>
          </>
        ) : (
          <>
            <span className="upload-icon"><ImagePlus size={26} strokeWidth={1.7} /></span>
            <span className="upload-text">
              <strong>Add an image</strong>
              <span>Drop it here or browse your files: JPG, JPEG or PNG</span>
            </span>
          </>
        )}
      </button>
      {preview && (
        <button className="icon-button remove" type="button" aria-label="Remove image" onClick={clearFile}>
          <X size={18} />
        </button>
      )}
    </div>
  );

  const settings = (
    <div className="settings">
      <fieldset className="modes">
        <legend>Search method</legend>
        {Object.entries(modes).map(([key, item]) => (
          <button
            key={key}
            type="button"
            className="mode-button"
            aria-pressed={mode === key}
            onClick={() => setMode(key)}
          >
            <ModeGlyph mode={key} />
            <span><strong>{item.label}</strong><small>{item.hint}</small></span>
          </button>
        ))}
      </fieldset>

      <fieldset className="descriptors" disabled={!usesShape}>
        <legend>Shape descriptor</legend>
        <div className="segmented">
          {Object.entries(DESCRIPTORS).map(([key, label]) => (
            <label key={key}>
              <input
                type="radio"
                name="descriptor"
                value={key}
                checked={descriptor === key}
                onChange={() => setDescriptor(key)}
              />
              <span>{label}</span>
            </label>
          ))}
        </div>
      </fieldset>

      <div className="k-row">
        <label htmlFor="k">Number of results</label>
        <output htmlFor="k">{topK}</output>
        <input
          id="k"
          type="range"
          min="1"
          max={MAXIMUM_K}
          value={topK}
          style={{ "--fill": `${((topK - 1) / (MAXIMUM_K - 1)) * 100}%` }}
          onChange={(event) => setTopK(Number(event.target.value))}
        />
      </div>

      <button className="search-button" type="button" onClick={search} disabled={loading}>
        <Search size={19} strokeWidth={2.2} />
        {loading ? "Searching…" : "Search"}
      </button>
    </div>
  );

  return (
    <div className={`app ${showingResults ? "is-results" : "is-home"}`}>
      <header className="topbar">
        <button type="button" className="brand" onClick={clearFile} aria-label="Back to home">
          <svg viewBox="0 0 32 32" aria-hidden="true">
            <circle cx="12.5" cy="16" r="10" className="b1" />
            <circle cx="20.5" cy="16" r="9" className="b2" />
          </svg>
          Visual Similarity
        </button>
        {dataset && (
          <p>
            {count(dataset.image_count)} images in {dataset.category_count} categories
            {dataset.skipped_count > 0 && `, ${dataset.skipped_count} unsupported files skipped`}
          </p>
        )}
        {report && <a href="#evaluation">Evaluation</a>}
      </header>

      <main>
        {!showingResults && (
          <div className="hero">
            <h1>Image Search by Visual Similarity</h1>
            <p>
              Choose a photo. Its colors or its contour are compared with the whole collection,
              without reading file names or categories.
            </p>
          </div>
        )}

        <section className="composer" aria-label="Search settings">
          {picker}
          {settings}
          <input
            ref={inputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            hidden
            onChange={(event) => selectFile(event.target.files?.[0])}
          />
        </section>
        {error && <p className="notice" role="alert">{error}</p>}
        {cacheStatus === "preparing" && (
          <p className="preparing" role="status">
            Preparing the collection. The first search may take a little longer.
          </p>
        )}

        {showingResults ? (
          <div className="workspace" ref={workspaceRef} aria-busy={loading}>
            <QueryPanel
              preview={preview}
              name={file?.name}
              explanation={queryExplanation}
              traced={traced}
              showShape={hasShape}
            />
            <div className="results">
              <div className="results-bar">
                <button type="button" className="text-button" onClick={clearFile}>
                  <ArrowLeft size={17} /> New image
                </button>
                {hasShape && (
                  <label className="switch">
                    <input type="checkbox" checked={traced} onChange={(event) => setTraced(event.target.checked)} />
                    <i aria-hidden="true" />
                    Trace the contour on photos
                  </label>
                )}
              </div>
              {shared !== null && (
                <p className="shared">
                  {shared === 0
                    ? "No image in common: the two methods do not measure the same thing."
                    : `${shared} image${shared > 1 ? "s" : ""} in common between the two methods.`}
                </p>
              )}
              {loading ? (
                <div className={`groups count-${modes[mode].runs.length}`} role="status" aria-label="Search in progress">
                  {modes[mode].runs.map((run) => (
                    <div className="group" key={run}>
                      <div className="grid">
                        {Array.from({ length: Math.min(topK, 6) }, (_, index) => <div className="skeleton" key={index} />)}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className={`groups count-${outcomes.length}`}>
                  {outcomes.map((outcome) => (
                    <ResultGroup
                      key={outcome.mode}
                      outcome={outcome}
                      traced={traced}
                      onOpen={(item, itemMode) =>
                        setDetail({
                          item,
                          mode: itemMode,
                          query: outcome.data.query_explanation,
                          descriptor: outcome.data.shape_descriptor,
                        })}
                    />
                  ))}
                </div>
              )}
            </div>
          </div>
        ) : (
          samples.length > 0 && (
            <section className="starter">
              <h2>Try an image from the test collection</h2>
              <div className="samples">
                {samples.map((sample) => (
                  <button
                    type="button"
                    key={sample.url}
                    aria-label={`Use the example ${readable(sample.category)}`}
                    onClick={() => selectSample(sample)}
                  >
                    <Photo src={sample.url} alt="" />
                    <span>{readable(sample.category)}</span>
                  </button>
                ))}
              </div>
            </section>
          )
        )}
      </main>

      {report && <Evaluation report={report} />}
      <DetailDialog detail={detail} preview={preview} name={file?.name} onClose={() => setDetail(null)} />
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
