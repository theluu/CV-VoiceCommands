// Biểu đồ SVG đơn giản (không cần thư viện).
export function lineChart(el, series, { yMax = null, yMin = 0, height = 180, xLabel = '' } = {}) {
  const W = el.clientWidth || 600, H = height, P = { l: 36, r: 10, t: 10, b: 40 };
  const n = Math.max(1, ...series.map((s) => s.values.length));
  const all = series.flatMap((s) => s.values).filter((v) => v != null);
  const hi = yMax ?? (all.length ? Math.max(1e-6, ...all) : 1), lo = yMin;
  const X = (i) => P.l + (i / Math.max(1, n - 1)) * (W - P.l - P.r);
  const Y = (v) => P.t + (1 - (v - lo) / (hi - lo || 1)) * (H - P.t - P.b);
  const grid = [0, 0.25, 0.5, 0.75, 1].map((f) => { const v = lo + f * (hi - lo); return `<line x1="${P.l}" x2="${W - P.r}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/><text x="${P.l - 6}" y="${Y(v) + 4}" text-anchor="end" class="axis">${+v.toFixed(2)}</text>`; }).join('');
  const lines = series.map((s) => {
    const pts = s.values.map((v, i) => (v == null ? null : `${X(i).toFixed(1)},${Y(v).toFixed(1)}`)).filter(Boolean).join(' ');
    return `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="2" ${s.dash ? 'stroke-dasharray="5 4"' : ''}/>`;
  }).join('');
  const legend = series.map((s, i) => `<g transform="translate(${P.l + i * 110},${H - 14})"><rect width="14" height="3" y="4" fill="${s.color}"/><text x="20" y="10" class="axis">${s.name}</text></g>`).join('');
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">${grid}${lines}${legend}<text x="${W - P.r}" y="${H - 4}" text-anchor="end" class="axis">${xLabel}</text></svg>`;
}

/** Ma trận nhầm lẫn dạng bảng tô màu theo tỉ lệ trong từng hàng. */
export function confusionTable(labels, cm) {
  const head = labels.map((l) => `<th title="${l.name}">${l.name}</th>`).join('');
  const rows = cm.map((row, i) => {
    const sum = row.reduce((a, b) => a + b, 0) || 1;
    return `<tr><th>${labels[i].name}</th>${row.map((v, j) => { const p = v / sum; const bg = i === j ? `rgba(76,212,113,${0.15 + p * 0.85})` : v ? `rgba(255,93,93,${0.15 + p * 0.85})` : 'transparent'; return `<td style="background:${bg}">${v || ''}</td>`; }).join('')}</tr>`;
  }).join('');
  return `<table class="cm"><thead><tr><th>Thật \\ Đoán</th>${head}</tr></thead><tbody>${rows}</tbody></table>`;
}
