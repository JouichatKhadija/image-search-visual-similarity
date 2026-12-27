import React, { useState } from "react";
import { percent } from "./format.js";

const pointList = (contour) => contour.points.map((point) => point.join(",")).join(" ");

/* The photograph is never cropped, stretched, tinted, or enlarged. */
export function Photo({ src, alt, explanation, traced = false, className = "", onError }) {
  // The outline must follow the displayed file, which can be larger than the measured image.
  const [size, setSize] = useState(null);
  return (
    <span className={`photo ${className}`}>
      <span className="photo-fit">
        <img
          src={src}
          alt={alt}
          onError={onError}
          onLoad={({ currentTarget }) =>
            setSize({ maxWidth: currentTarget.naturalWidth, maxHeight: currentTarget.naturalHeight })}
        />
        {traced && size && explanation?.contour && (
          <svg
            className="trace"
            viewBox={`0 0 ${explanation.width} ${explanation.height}`}
            style={size}
            aria-hidden="true"
          >
            <polygon className="trace-edge" points={pointList(explanation.contour)} />
            <polygon points={pointList(explanation.contour)} />
          </svg>
        )}
      </span>
    </span>
  );
}

/* The measured contour, drawn apart from the photograph. */
export function Silhouette({ explanation, className = "" }) {
  if (!explanation?.contour) {
    return <span className={`silhouette is-missing ${className}`}>No reliable contour</span>;
  }
  const { width, height, contour } = explanation;
  return (
    <svg
      className={`silhouette ${className}`}
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label="Measured contour"
    >
      <polygon points={pointList(contour)} />
    </svg>
  );
}

export function Palette({ explanation, detailed = false }) {
  if (!explanation?.colors?.length) return null;
  const { colors } = explanation;
  return (
    <span className="palette-block">
      <span className="palette" role="img" aria-label="Measured dominant colors">
        {colors.map((color) => (
          <i key={color.hex} style={{ flexGrow: color.share * 100, background: color.hex }} />
        ))}
      </span>
      {detailed && (
        <span className="palette-legend">
          {colors.slice(0, 4).map((color) => (
            <span key={color.hex}>
              <i style={{ background: color.hex }} />
              {percent(color.share, 0)}
            </span>
          ))}
        </span>
      )}
    </span>
  );
}

export function ModeGlyph({ mode }) {
  if (mode === "color" || mode === "semantic") {
    return (
      <svg className="glyph" viewBox="0 0 48 32" aria-hidden="true">
        <rect width="12" height="32" className="g1" />
        <rect x="12" width="18" height="32" className="g2" />
        <rect x="30" width="7" height="32" className="g3" />
        <rect x="37" width="11" height="32" className="g4" />
      </svg>
    );
  }
  const outline = "M8 26C3 17 9 5 19 7c5 1 6-4 13-3 9 1 12 11 7 17-5 5-10 2-15 5-5 4-12 6-16 0Z";
  if (mode === "shape") {
    return (
      <svg className="glyph" viewBox="0 0 48 32" aria-hidden="true">
        <path className="g-line" d={outline} />
      </svg>
    );
  }
  return (
    <svg className="glyph" viewBox="0 0 48 32" aria-hidden="true">
      <rect width="8" height="32" className="g1" />
      <rect x="8" width="10" height="32" className="g2" />
      <rect x="18" width="4" height="32" className="g3" />
      <path className="g-line" d={outline} transform="translate(25 6) scale(.52 .64)" />
    </svg>
  );
}
