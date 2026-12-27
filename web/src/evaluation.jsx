import React from "react";
import { METHOD_NAMES, MODES, count, percent, seconds } from "./format.js";

export function Evaluation({ report }) {
  const { cutoffs } = report;
  const rows = report.evaluations.filter((item) => item.mode === "color" || item.mode === "shape");
  const maximum = Math.max(...rows.flatMap((row) => cutoffs.map((k) => row.metrics[`top_${k}_accuracy`])));
  return (
    <section className="evaluation" id="evaluation">
      <div className="evaluation-intro">
        <h2>Measured accuracy of both methods</h2>
        <p>
          {count(rows[0].query_count)} searches over {count(rows[0].reference_count)} images. A result is correct when it
          belongs to the same category as the query image.
        </p>
        <p>Top-5: share of searches with at least one correct result among the first five.</p>
      </div>
      <div className="table-scroll" tabIndex={0} role="region" aria-label="Evaluation table">
        <table>
          <thead>
            <tr>
              <th scope="col">Method</th>
              {cutoffs.map((k) => <th scope="col" key={k}>Top-{k}</th>)}
              <th scope="col">Mean time</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const method = row.color_metric || row.shape_descriptor;
              return (
                <tr key={`${row.mode}-${method}`} className={`row-${row.mode}`}>
                  <th scope="row">{METHOD_NAMES[method]}<small>{MODES[row.mode].label}</small></th>
                  {cutoffs.map((k) => {
                    const value = row.metrics[`top_${k}_accuracy`];
                    return (
                      <td key={k}>
                        {percent(value)}
                        <span className="bar"><i style={{ width: `${(value / maximum) * 100}%` }} /></span>
                      </td>
                    );
                  })}
                  <td>{seconds(row.runtime.mean_seconds)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
