let lastCorr = null;
// Colonnes affichées : celles du jeu courant (après la séparation, train + test prétraités).
const viz = { columns: state.columns, numeric: state.numeric, categorical: state.categorical };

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

  $('#viz-dup-count').textContent = `${o.duplicates.count} copie(s) à supprimer`;
  renderDuplicates($('#viz-dup-table'), o.duplicates);

  $('#viz-missing-table').innerHTML = `<table><thead><tr><th>Attribut</th><th>Manquantes</th></tr></thead><tbody>
    ${o.missing.map((m) => `<tr><td>${esc(m.column)}</td><td class="num">${m.count}</td></tr>`).join('')}
    </tbody></table>`;
}

const num = (v) => (typeof v === 'number' ? v.toLocaleString('fr-FR', { maximumFractionDigits: 2 }) : v);

function distColumns() {
  const kind = $('#dist-kind').value;
  return kind === 'numeric' ? viz.numeric : kind === 'categorical' ? viz.categorical : viz.columns;
}
function syncDistControls() {
  fillSelect($('#dist-col'), distColumns());
  $('#dist-bins-field').hidden = !viz.numeric.includes($('#dist-col').value);
}
$('#dist-kind').addEventListener('change', syncDistControls);
$('#dist-col').addEventListener('change', syncDistControls);

$('#btn-dist').addEventListener('click', () => run(async () => {
  const c = $('#dist-col').value;
  if (!c) throw new Error('Aucun attribut de ce type dans le jeu.');
  const d = await API.distribution(c, viz.numeric.includes(c) ? $('#dist-bins').value : '');
  const numeric = d.kind === 'numeric';
  const labels = numeric ? d.counts.map((_, i) => `${num(d.edges[i])} – ${num(d.edges[i + 1])}`) : d.labels;
  drawChart('dist-chart', {
    type: 'bar',
    data: { labels, datasets: [{ data: d.counts, backgroundColor: numeric ? COLORS.num : COLORS.cat,
      borderRadius: numeric ? 2 : 6, barPercentage: numeric ? 1 : 0.8, categoryPercentage: numeric ? 1 : 0.85,
      borderColor: '#fff', borderWidth: numeric ? 1 : 0 }] },
    options: {
      maintainAspectRatio: false, animation: { duration: 250 },
      plugins: { legend: { display: false },
        title: { display: true, text: numeric ? `Histogramme de ${c}` : `Effectifs de ${c}`, color: COLORS.ink, font: { size: 14, weight: '500' } },
        tooltip: { callbacks: { label: (ctx) => `${ctx.parsed.y} ligne(s), ${(ctx.parsed.y / d.n * 100).toFixed(1)} %` } } },
      scales: {
        x: { grid: { display: false }, ticks: { maxRotation: 45, autoSkip: true }, title: { display: true, text: c } },
        y: { beginAtZero: true, grid: { color: COLORS.rule }, ticks: { precision: 0 }, title: { display: true, text: 'Effectif' } },
      },
    },
  });
  $('#dist-note').textContent = (numeric
    ? `${d.counts.length} intervalles${d.auto ? ' (choix automatique)' : ''}, ${d.n} valeurs.`
    : `${d.distinct} modalité(s), ${d.n} valeurs.`) + (d.missing ? ` ${d.missing} valeur(s) manquante(s) non tracée(s).` : '');
}));

function boxSvg(b) {
  const W = 720, H = 170, L = 90, R = W - 90, y = 70, h = 44;
  const lo = Math.min(b.min, b.low), hi = Math.max(b.max, b.high);
  const X = (v) => L + ((v - lo) / (hi - lo || 1)) * (R - L);
  const tick = (v, label, top = false) => `<line x1="${X(v)}" y1="${y + h / 2 + 30}" x2="${X(v)}" y2="${y + h / 2 + 36}" stroke="#ccc"/>
    <text x="${X(v)}" y="${top ? y - h / 2 - 12 : y + h / 2 + 52}" text-anchor="middle"${top ? ' class="lbl"' : ''}>${label}</text>`;
  return `<svg class="box-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Boxplot de ${esc(b.column)}">
    <rect x="${X(b.low)}" y="${y - h / 2 - 6}" width="${X(b.high) - X(b.low)}" height="${h + 12}" fill="#f6f9fe" rx="6"/>
    <line x1="${X(b.low)}" y1="${y - h / 2 - 6}" x2="${X(b.low)}" y2="${y + h / 2 + 6}" stroke="${COLORS.cat}" stroke-dasharray="4 3"/>
    <line x1="${X(b.high)}" y1="${y - h / 2 - 6}" x2="${X(b.high)}" y2="${y + h / 2 + 6}" stroke="${COLORS.cat}" stroke-dasharray="4 3"/>
    <line x1="${X(b.whisker_low)}" y1="${y}" x2="${X(b.q1)}" y2="${y}" stroke="${COLORS.ink}" stroke-width="1.5"/>
    <line x1="${X(b.q3)}" y1="${y}" x2="${X(b.whisker_high)}" y2="${y}" stroke="${COLORS.ink}" stroke-width="1.5"/>
    <line x1="${X(b.whisker_low)}" y1="${y - 10}" x2="${X(b.whisker_low)}" y2="${y + 10}" stroke="${COLORS.ink}" stroke-width="1.5"/>
    <line x1="${X(b.whisker_high)}" y1="${y - 10}" x2="${X(b.whisker_high)}" y2="${y + 10}" stroke="${COLORS.ink}" stroke-width="1.5"/>
    <rect x="${X(b.q1)}" y="${y - h / 2}" width="${Math.max(1, X(b.q3) - X(b.q1))}" height="${h}" fill="${COLORS.num}" fill-opacity=".18" stroke="${COLORS.num}" stroke-width="2" rx="4"/>
    <line x1="${X(b.median)}" y1="${y - h / 2}" x2="${X(b.median)}" y2="${y + h / 2}" stroke="${COLORS.ink}" stroke-width="2.5"/>
    ${b.outliers.map((o) => `<circle cx="${X(o.value)}" cy="${y}" r="4.5" fill="#fff" stroke="#b3261e" stroke-width="1.8"><title>ligne ${o.row} : ${num(o.value)}</title></circle>`).join('')}
    ${tick(b.q1, `Q1 ${num(b.q1)}`, true)}${tick(b.median, `médiane ${num(b.median)}`)}${tick(b.q3, `Q3 ${num(b.q3)}`, true)}
    <text x="${X(b.low)}" y="${H - 4}" text-anchor="start">borne basse ${num(b.low)}</text>
    <text x="${X(b.high)}" y="${H - 4}" text-anchor="end">borne haute ${num(b.high)}</text>
  </svg>`;
}

const boxChecked = () => $$('#box-cols input:checked').map((i) => i.value);
function updateBoxCount() {
  const n = boxChecked().length;
  $('#box-count').textContent = n ? `${n} attribut${n > 1 ? 's' : ''} choisi${n > 1 ? 's' : ''}.` : 'Aucun attribut choisi.';
}
function renderBoxPicker() {
  const before = new Set(boxChecked());
  const cols = viz.numeric.filter((c) => c !== state.target);
  const keep = cols.filter((c) => before.has(c));
  const checked = new Set(keep.length ? keep : cols.slice(0, 1));
  $('#box-cols').innerHTML = cols.map((c) => `<label class="pick"><input type="checkbox" value="${esc(c)}"${checked.has(c) ? ' checked' : ''}><span>${esc(c)}</span></label>`).join('')
    || '<span class="muted small">Aucun attribut numérique dans le jeu.</span>';
  updateBoxCount();
}
$('#box-cols').addEventListener('change', updateBoxCount);
$('#box-all').addEventListener('click', () => { $$('#box-cols input').forEach((i) => (i.checked = true)); updateBoxCount(); });
$('#box-none').addEventListener('click', () => { $$('#box-cols input').forEach((i) => (i.checked = false)); updateBoxCount(); });

function boxItem(b, open) {
  const pct = (b.outliers.length / b.n * 100).toFixed(1);
  const head = `<div class="box-item-head"><h4>${esc(b.column)}</h4>
    <span class="${b.outliers.length ? 'warn' : 'muted'} small">${b.outliers.length ? `${b.outliers.length} outlier(s) sur ${b.n} valeurs (${pct} %)` : 'aucun outlier'}</span></div>`;
  const table = b.outliers.length
    ? `<details class="detect"${open ? ' open' : ''}><summary>Voir les lignes concernées</summary>
       <div class="table-wrap"><table><thead><tr><th>Ligne</th><th>Valeur</th><th>Côté</th></tr></thead><tbody>
       ${b.outliers.map((o) => `<tr><td class="num">${esc(o.row)}</td><td class="num">${esc(num(o.value))}</td><td>${o.value < b.low ? 'sous la borne basse' : 'au-dessus de la borne haute'}</td></tr>`).join('')}
       </tbody></table></div></details>`
    : '';
  return `<div class="box-item">${head}${boxSvg(b)}${table}</div>`;
}

$('#btn-box').addEventListener('click', () => run(async () => {
  const cols = boxChecked();
  if (!cols.length) throw new Error('Cochez au moins un attribut.');
  const all = await Promise.all(cols.map((c) => API.box(c)));
  $('#box-plot').innerHTML = all.map((b) => boxItem(b, all.length === 1)).join('')
    + `<p class="inline-note">C'est la même règle qu'à l'étape « Traiter les outliers » de Prétraiter.</p>`;
}));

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
  syncDistControls();
  renderBoxPicker();
};
PAGE.onOverview = (o) => {
  Object.assign(viz, { columns: o.columns, numeric: o.numeric_columns, categorical: o.categorical_columns });
  PAGE.refresh();
  renderVizTables(o);
};
