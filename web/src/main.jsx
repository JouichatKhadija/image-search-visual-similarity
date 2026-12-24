import React, { useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Clock3,
  Image as ImageIcon,
  Palette,
  Search,
  Shapes,
  SlidersHorizontal,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import "./styles.css";

const API = "";
const MODE_LABELS = {
  color: "Couleur",
  shape: "Forme",
  semantic: "Recherche similaire",
};

function App() {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [mode, setMode] = useState("semantic");
  const [topK, setTopK] = useState(6);
  const [results, setResults] = useState([]);
  const [meta, setMeta] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function selectFile(selected) {
    if (!selected) return;
    if (!["image/jpeg", "image/png"].includes(selected.type)) {
      setError("Veuillez choisir une image JPG, JPEG ou PNG.");
      return;
    }
    setError("");
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
  }

  function clearFile() {
    if (preview) URL.revokeObjectURL(preview);
    setFile(null);
    setPreview("");
    setResults([]);
    setMeta(null);
  }

  async function search() {
    if (!file) {
      setError("Sélectionnez une image requête.");
      return;
    }
    setLoading(true);
    setError("");
    setResults([]);
    setMeta(null);
    const form = new FormData();
    form.append("image", file);
    form.append("mode", mode);
    form.append("top_k", String(topK));
    try {
      const response = await fetch(`${API}/api/search`, {
        method: "POST",
        body: form,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "La recherche a échoué.");
      setResults(data.results);
      setMeta(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark"><Sparkles size={18} /></div>
          <div>
            <strong>Visual Search</strong>
            <span>Image similarity</span>
          </div>
        </div>
        <div className="status"><span /> Local dataset</div>
      </header>

      <div className="layout">
        <aside className="sidebar">
          <div className="section-heading">
            <span>Recherche</span>
            <SlidersHorizontal size={16} />
          </div>

          <div
            className={`upload-zone ${preview ? "has-image" : ""}`}
            role="button"
            tabIndex={0}
            onClick={() => inputRef.current?.click()}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                inputRef.current?.click();
              }
            }}
          >
            {preview ? (
              <>
                <img src={preview} alt="Image requête" />
                <span className="replace">Changer l’image</span>
                <button
                  className="remove"
                  type="button"
                  aria-label="Supprimer"
                  onClick={(event) => {
                    event.stopPropagation();
                    clearFile();
                  }}
                >
                  <X size={15} />
                </button>
              </>
            ) : (
              <>
                <div className="upload-icon"><Upload size={21} /></div>
                <strong>Ajouter une image</strong>
                <span>JPG, JPEG ou PNG</span>
              </>
            )}
          </div>
          <input
            ref={inputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            hidden
            onChange={(event) => selectFile(event.target.files?.[0])}
          />

          <label className="control-label">Mode de recherche</label>
          <div className="mode-grid">
            <button
              className={mode === "color" ? "active" : ""}
              type="button"
              onClick={() => setMode("color")}
            >
              <Palette size={18} />
              <span><strong>Couleur</strong><small>Histogramme HSV</small></span>
            </button>
            <button
              className={mode === "shape" ? "active" : ""}
              type="button"
              onClick={() => setMode("shape")}
            >
              <Shapes size={18} />
              <span><strong>Forme</strong><small>Forme dans la catégorie reconnue</small></span>
            </button>
            <button
              className={mode === "semantic" ? "active" : ""}
              type="button"
              onClick={() => setMode("semantic")}
            >
              <Sparkles size={18} />
              <span><strong>Recherche similaire</strong><small>Images de la même catégorie</small></span>
            </button>
          </div>

          <div className="k-row">
            <label className="control-label" htmlFor="k">Nombre de résultats</label>
            <div className="k-value">{topK}</div>
          </div>
          <input
            id="k"
            className="range"
            type="range"
            min="1"
            max="20"
            value={topK}
            onChange={(event) => setTopK(Number(event.target.value))}
          />

          {error && <div className="error">{error}</div>}

          <button className="search-button" type="button" onClick={search} disabled={loading}>
            {loading ? <span className="spinner" /> : <Search size={18} />}
            {loading ? "Recherche…" : "Lancer la recherche"}
          </button>
        </aside>

        <section className="workspace">
          <div className="workspace-header">
            <div>
              <span className="eyebrow">Résultats</span>
              <h1>{meta ? `${meta.top_k} images similaires` : "Galerie visuelle"}</h1>
            </div>
            {meta && (
              <div className="meta">
                <div><Clock3 size={15} /><span>{meta.execution_seconds}s</span></div>
                <div><ImageIcon size={15} /><span>{MODE_LABELS[meta.mode] || meta.mode}</span></div>
                {(meta.mode === "semantic" || meta.mode === "shape") && (
                  <span className="score-hint">
                    Catégorie retenue : {meta.query_label}
                  </span>
                )}
              </div>
            )}
          </div>

          {loading ? (
            <div className="grid">
              {Array.from({ length: topK }).map((_, index) => (
                <div className="skeleton" key={index} />
              ))}
            </div>
          ) : results.length ? (
            <div className="grid">
              {results.map((item) => (
                <article className="result-card" key={item.image_id}>
                  <div className="image-wrap">
                    <img src={item.url} alt={item.filename} />
                    <span className="rank">#{item.rank}</span>
                  </div>
                  <div className="card-info">
                    <div>
                      <strong>{item.filename}</strong>
                      <span>{item.image_id.split("/")[0] || "Dataset"}</span>
                    </div>
                    <b>{item.score.toFixed(4)}</b>
                  </div>
                </article>
              ))}
            </div>
          ) : (
            <div className="empty">
              <div className="empty-art">
                <div className="empty-ring ring-one" />
                <div className="empty-ring ring-two" />
                <ImageIcon size={32} />
              </div>
              <h2>
                {(meta?.mode === "semantic" || meta?.mode === "shape")
                  ? `Aucune image de « ${meta.query_label} » dans la collection`
                  : "Prêt à rechercher"}
              </h2>
              <p>
                {(meta?.mode === "semantic" || meta?.mode === "shape")
                  ? "Ajoutez des images de cette catégorie à la collection locale."
                  : "Ajoutez une image, choisissez un mode et lancez la comparaison."}
              </p>
            </div>
          )}
        </section>
      </div>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
