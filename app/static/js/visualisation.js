let lastCorr = null;

$$('.subtab').forEach((b) => b.addEventListener('click', () => {
  $$('.subtab').forEach((x) => x.classList.toggle('active', x === b));
  $$('.viz-panel').forEach((p) => (p.hidden = p.id !== `viz-${b.dataset.viz}`));
}));

function renderVizTables(o) {
  $('#viz-shape').textContent = `shape (${o.shape[0]}, ${o.shape[1]})`;
  renderTable($('#viz-head-table'), o.head.columns, o.head.rows);
  renderTable($('#viz-types-table'), ['Attribut', 'Type', 'Valeurs présentes', 'Valeurs distinctes'],
    o.dtypes.map((d) => [d.column, d.dtype, d.non_null, d.unique]));

  const r2 = (v) => (typeof v === 'number' ? Math.round(v * 100) / 100 : v);
  renderTable($('#viz-stats-table'), ['Attribut', 'min', 'Q1', 'médiane', 'Q3', 'max', 'moyenne', 'écart-type'],
    (o.stats || []).map((s) => [s.column, ...[s.min, s.q1, s.median, s.q3, s.max, s.mean, s.std].map(r2)]));

  $('#viz-dup-count').textContent = `${o.duplicates.count} en double`;
  if (o.duplicates.count) renderTable($('#viz-dup-table'), o.duplicates.columns, o.duplicates.rows);
  else $('#viz-dup-table').innerHTML = '<div class="empty">Aucune ligne en double.</div>';

  $('#viz-missing-table').innerHTML = `<table><thead><tr><th>Attribut</th><th>Manquantes</th><th>Part</th></tr></thead><tbody>
    ${o.missing.map((m) => `<tr><td>${esc(m.column)}</td><td class="num">${m.count}</td>
      <td><div class="bar-cell">${m.count ? `<div class="bar" style="width:${Math.max(4, m.percent * 2.4)}px"></div>` : ''}${m.percent} %</div></td></tr>`).join('')}
    </tbody></table>`;
}

const plotBtn = (btn, sel, type, target, extra) => $(btn).addEventListener('click', () => run(async () => {
  const c = $(sel).value;
  if (!c) throw new Error('Aucun attribut de ce type dans le jeu.');
  const r = await API.plot(type, c, extra ? extra() : undefined);
  showImage($(target), r.image, `${type} ${c}`);
}));
plotBtn('#btn-hist', '#hist-col', 'hist', '#hist-plot', () => +$('#hist-bins').value);
plotBtn('#btn-cat', '#cat-col', 'catdist', '#cat-plot');
plotBtn('#btn-box', '#box-col', 'box', '#box-plot');

function renderCorr() {
  const d = lastCorr; if (!d) return;
  const percent = $('#corr-mode').value === 'percent';
  const cell = (v) => {
    const a = Math.abs(v);
    const bg = v >= 0 ? `rgba(47,111,223,${0.08 + a * 0.92})` : `rgba(140,203,247,${0.08 + a * 0.92})`;
    return `<td style="background:${bg};color:${a > 0.6 && v >= 0 ? '#fff' : 'inherit'}">${percent ? `${(v * 100).toFixed(0)} %` : v.toFixed(2)}</td>`;
  };
  $('#corr-table').innerHTML = `<table class="corr"><thead><tr><th></th>${d.columns.map((c) => `<th>${esc(c)}</th>`).join('')}</tr></thead>
    <tbody>${d.matrix.map((row, i) => `<tr><td>${esc(d.columns[i])}</td>${row.map(cell).join('')}</tr>`).join('')}</tbody></table>`;
}
$('#btn-corr').addEventListener('click', () => run(async () => {
  lastCorr = await API.correlation($('#corr-method').value);
  renderCorr();
}));
$('#corr-mode').addEventListener('change', renderCorr);

PAGE.refresh = () => {
  fillSelect($('#hist-col'), state.numeric);
  fillSelect($('#cat-col'), state.categorical);
  fillSelect($('#box-col'), state.numeric);
};
PAGE.onOverview = renderVizTables;
