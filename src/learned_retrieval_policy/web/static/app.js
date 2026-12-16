/* Self-contained SVG chart helpers and UI utilities (zero external CDN dependencies) */

window.LRP = (() => {
  const COLORS = {
    stop: "#22c55e",
    retrieve: "#f59e0b",
    rerank: "#a855f7",
    accent: "#38bdf8",
    muted: "#93a4bf",
    grid: "#253452",
  };

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function renderProbBars(container, probs) {
    const order = ["stop", "retrieve", "rerank"];
    container.innerHTML = order
      .map((act) => {
        const pct = ((probs[act] || 0) * 100).toFixed(1);
        return `
          <div style="margin-bottom:0.55rem">
            <div style="display:flex;justify-content:space-between;font-size:0.84rem;margin-bottom:0.2rem">
              <span style="text-transform:uppercase;font-weight:600">${act}</span>
              <span class="mono">${pct}%</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" style="width:${pct}%;background:${COLORS[act]}"></div>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderAttentionHeatmap(container, matrix) {
    let html = `<div class="heatmap"><div></div><div class="muted mono" style="text-align:center">R1</div><div class="muted mono" style="text-align:center">R2</div><div class="muted mono" style="text-align:center">R3</div>`;
    matrix.forEach((row, i) => {
      html += `<div class="muted mono" style="align-self:center">Row ${i + 1}${i === 0 ? " ★" : ""}</div>`;
      row.forEach((v) => {
        const alpha = Math.min(0.95, Math.max(0.1, v));
        html += `<div class="hm-cell" style="background:rgba(56,189,248,${alpha.toFixed(2)});color:#fff">${v.toFixed(2)}</div>`;
      });
    });
    html += `</div>`;
    container.innerHTML = html;
  }

  function renderSensitivities(container, items) {
    const maxAbs = Math.max(0.05, ...items.map((x) => Math.abs(x.delta_prob)));
    container.innerHTML = items
      .map((item) => {
        const w = Math.min(100, (Math.abs(item.delta_prob) / maxAbs) * 100).toFixed(1);
        const col = item.delta_prob >= 0 ? COLORS.accent : COLORS.retrieve;
        return `
          <div style="margin-bottom:0.45rem">
            <div style="display:flex;justify-content:space-between;font-size:0.82rem">
              <span>Rank ${item.doc_rank} · Fact ${item.fact} <span class="muted">(score ${item.score.toFixed(2)})</span></span>
              <span class="mono">${item.delta_prob >= 0 ? "+" : ""}${item.delta_prob.toFixed(3)}</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${w}%;background:${col}"></div></div>
          </div>`;
      })
      .join("");
  }

  function renderLineChart(container, seriesMap, title) {
    const W = 540, H = 220, P = 36;
    const keys = Object.keys(seriesMap);
    if (!keys.length) {
      container.innerHTML = `<p class="muted">No training curves available.</p>`;
      return;
    }
    const maxLen = Math.max(...keys.map((k) => seriesMap[k].length));
    const allVals = keys.flatMap((k) => seriesMap[k]);
    const maxY = Math.max(0.1, ...allVals);
    const palette = ["#38bdf8", "#22c55e", "#f59e0b", "#a855f7"];

    const paths = keys.map((k, idx) => {
      const pts = seriesMap[k]
        .map((v, i) => {
          const x = P + (i / Math.max(1, maxLen - 1)) * (W - 2 * P);
          const y = H - P - (v / maxY) * (H - 2 * P);
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ");
      return `<polyline fill="none" stroke="${palette[idx % palette.length]}" stroke-width="2.2" points="${pts}" />`;
    });

    const legend = keys
      .map(
        (k, idx) =>
          `<span style="margin-right:1rem;font-size:0.8rem"><span style="display:inline-block;width:10px;height:10px;background:${palette[idx % palette.length]};border-radius:2px;margin-right:4px"></span>${esc(k)}</span>`
      )
      .join("");

    container.innerHTML = `
      <div style="margin-bottom:0.4rem">${legend}</div>
      <svg class="chart" viewBox="0 0 ${W} ${H}">
        <line x1="${P}" y1="${H - P}" x2="${W - P}" y2="${H - P}" stroke="${COLORS.grid}" />
        <line x1="${P}" y1="${P}" x2="${P}" y2="${H - P}" stroke="${COLORS.grid}" />
        <text x="${P}" y="${P - 10}" fill="${COLORS.muted}" font-size="11">${esc(title)} (max ${maxY.toFixed(2)})</text>
        ${paths.join("")}
      </svg>`;
  }

  function renderGroupedHistogram(container, bins, series) {
    const W = 580, H = 220, P = 34;
    const nBins = bins.length - 1;
    const maxCount = Math.max(1, ...series.flatMap((s) => s.counts));
    const groupW = (W - 2 * P) / nBins;
    const barW = Math.max(3, (groupW - 6) / series.length);

    let bars = "";
    for (let b = 0; b < nBins; b++) {
      series.forEach((s, si) => {
        const c = s.counts[b] || 0;
        const h = (c / maxCount) * (H - 2 * P);
        const x = P + b * groupW + 3 + si * barW;
        const y = H - P - h;
        bars += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" fill="${s.color}" opacity="0.85" />`;
      });
      const lx = P + b * groupW + groupW / 2;
      bars += `<text x="${lx.toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="${COLORS.muted}" font-size="10">${bins[b].toFixed(1)}</text>`;
    }

    const legend = series
      .map(
        (s) =>
          `<span style="margin-right:1rem;font-size:0.8rem"><span style="display:inline-block;width:10px;height:10px;background:${s.color};border-radius:2px;margin-right:4px"></span>${esc(s.label)}</span>`
      )
      .join("");

    container.innerHTML = `
      <div style="margin-bottom:0.4rem">${legend}</div>
      <svg class="chart" viewBox="0 0 ${W} ${H}">
        <line x1="${P}" y1="${H - P}" x2="${W - P}" y2="${H - P}" stroke="${COLORS.grid}" />
        ${bars}
      </svg>`;
  }

  return {
    esc,
    COLORS,
    renderProbBars,
    renderAttentionHeatmap,
    renderSensitivities,
    renderLineChart,
    renderGroupedHistogram,
  };
})();
