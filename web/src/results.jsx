import React, { useEffect, useRef } from "react";
import { X } from "lucide-react";
import {
  CONTOUR_SOURCES,
  RESULT_TITLES,
  count,
  describeMethod,
  distance,
  percent,
  readable,
  seconds,
} from "./format.js";
import { Palette, Photo, Silhouette } from "./visuals.jsx";

function Evidence({ mode, explanation }) {
  return mode === "shape" ? <Silhouette explanation={explanation} /> : <Palette explanation={explanation} />;
}

function ResultCard({ item, mode, traced, onOpen }) {
  return (
    <button
      type="button"
      className="result-card"
      style={{ "--order": Math.min(item.rank, 12) }}
      onClick={() => onOpen(item, mode)}
    >
      <Photo
        src={item.url}
        alt={`${readable(item.category)}, ${item.filename}`}
        explanation={item.explanation}
        traced={traced && mode === "shape"}
      />
      <span className={`card-evidence evidence-${mode}`}>
        <Evidence mode={mode} explanation={item.explanation} />
      </span>
      <span className="card-info">
        <span className="rank">{item.rank}</span>
        <span className="card-name">
          <strong>{readable(item.category)}</strong>
          <small>{item.filename}</small>
        </span>
        <span className="card-score">
          <b>{distance(item.score)}</b>
          <small>distance</small>
        </span>
      </span>
    </button>
  );
}

function Diagnostics({ data, mode }) {
  const method = describeMethod(mode, data.shape_descriptor);
  return (
    <dl className="diagnostics">
      <div><dt>Descriptor</dt><dd>{method.descriptor}</dd></div>
      <div><dt>Measure</dt><dd>{method.metric}</dd></div>
      <div><dt>Compared images</dt><dd>{count(data.compared_references)}</dd></div>
      <div><dt>Search time</dt><dd>{seconds(data.execution_seconds)}</dd></div>
    </dl>
  );
}

export function ResultGroup({ outcome, traced, onOpen }) {
  const { data, error, mode } = outcome;
  return (
    <section className={`group group-${mode}`} aria-label={RESULT_TITLES[mode]}>
      <h2>{RESULT_TITLES[mode]}</h2>
      {error ? (
        <p className="notice" role="alert">{error}</p>
      ) : (
        <>
          <p className="group-note">
            {data.top_k} {data.top_k === 1 ? "result" : "results"}, from closest to farthest. {data.score_description}
          </p>
          <Diagnostics data={data} mode={mode} />
          {data.query_label && <p className="group-note">Predicted category: {data.query_label}</p>}
          {data.skipped_count > 0 && (
            <details className="skipped">
              <summary>
                {count(data.skipped_count)} references skipped{" "}
                {mode === "shape" ? "(no reliable contour or unreadable)" : "(unreadable)"}
              </summary>
              <p>{data.skipped_references.join(", ")}</p>
            </details>
          )}
          {data.results.length ? (
            <div className="grid">
              {data.results.map((item) => (
                <ResultCard key={item.image_id} item={item} mode={mode} traced={traced} onOpen={onOpen} />
              ))}
            </div>
          ) : (
            <p className="notice">No image of this category in the local collection.</p>
          )}
        </>
      )}
    </section>
  );
}

export function QueryPanel({ preview, name, explanation, traced, showShape }) {
  return (
    <aside className="query-panel" aria-label="Query image">
      <h2>Query image</h2>
      <Photo src={preview} alt="Query image" explanation={explanation} traced={traced && showShape} />
      <p className="query-name">{name}</p>
      {explanation && (
        <div className="query-evidence">
          <div>
            <h3>Dominant colors</h3>
            <Palette explanation={explanation} detailed />
          </div>
          <div>
            <h3>Measured contour</h3>
            <Silhouette explanation={explanation} />
            {explanation.contour && (
              <p>
                {percent(explanation.contour.area_fraction)} of the image.{" "}
                {CONTOUR_SOURCES[explanation.contour.source]}.
              </p>
            )}
          </div>
        </div>
      )}
    </aside>
  );
}

function DetailSide({ title, subtitle, src, explanation }) {
  return (
    <figure>
      <Photo src={src} alt={title} />
      <figcaption><strong>{title}</strong><span>{subtitle}</span></figcaption>
      <Palette explanation={explanation} detailed />
      <Silhouette explanation={explanation} />
      {explanation?.contour && <p>Contour: {percent(explanation.contour.area_fraction)} of the image</p>}
    </figure>
  );
}

export function DetailDialog({ detail, preview, name, onClose }) {
  const ref = useRef(null);
  useEffect(() => {
    if (detail) ref.current?.showModal();
  }, [detail]);
  if (!detail) return null;
  const { item, mode, query } = detail;
  return (
    <dialog
      ref={ref}
      className={`detail detail-${mode}`}
      aria-label="Detailed comparison"
      onClose={onClose}
      onClick={(event) => event.target === ref.current && ref.current.close()}
    >
      <div className="detail-body">
        <header>
          <div>
            <h2>Why this result?</h2>
            <p>
              {mode === "shape"
                ? "Only the two contours are compared, whatever the colors."
                : "Only the color distribution is compared, whatever the object."}
            </p>
          </div>
          <button type="button" className="icon-button" aria-label="Close" onClick={() => ref.current.close()}>
            <X size={20} />
          </button>
        </header>
        <div className="detail-sides">
          <DetailSide title="Query image" subtitle={name} src={preview} explanation={query} />
          <DetailSide
            title={`Result ${item.rank}`}
            subtitle={`${readable(item.category)}, ${item.filename}`}
            src={item.url}
            explanation={item.explanation}
          />
        </div>
        <p className="detail-score">
          <b>{distance(item.score)}</b>
          <span>{describeMethod(mode, detail.descriptor).metric}. 0 means identical.</span>
        </p>
      </div>
    </dialog>
  );
}
