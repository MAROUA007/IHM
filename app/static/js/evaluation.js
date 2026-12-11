function renderEval() {
  const model = $('#eval-model').value, r = state.trained[model];
  $('#eval-empty').hidden = !!r;
  $('#eval-content').hidden = !r;
  if (!r) return;
  const m = r.metrics;
  $('#metric-bars').innerHTML = METRICS.map(([k, l]) => {
    const v = m[k];
    return `<div class="mrow"><span class="mname">${l}</span><span class="ticks">${ticks(40, v != null ? Math.round(v * 40) : 0)}</span>
      <span class="mval">${v != null ? fmt(v) : '—'}</span></div>`;
  }).join('');

  const { labels, matrix } = r.confusion_matrix;
  const total = matrix.flat().reduce((a, v) => a + v, 0);
  const correct = labels.reduce((a, _, i) => a + matrix[i][i], 0);
  $('#dot-grid').innerHTML = Array.from({ length: total }, (_, i) =>
    i < correct ? `<i class="ok${i % 3 === 1 ? ' h' : ''}"></i>` : '<i class="ko"></i>').join('');
  $('#dot-count').textContent = `${correct}/${total}`;

   const examples = r.confusion_matrix.examples;
  $('#cm-detail').hidden = true;
  $('#cm-help').textContent = examples
    ? 'Cliquez sur une case non vide pour voir les observations du test.'
    : 'Réentraînez ce modèle pour explorer les observations de chaque case.';

  const header = labels.map(label => `<th scope="col">${esc(label)}</th>`).join('');

  const body = matrix.map((row, i) => {
    const cells = row.map((count, j) => {
      const css = i === j ? 'diag' : (count ? 'err' : 'zero');

      if (!examples || count === 0) {
        return `<td class="${css}">${count}</td>`;
      }

      const description = `Réelle ${labels[i]}, prédite ${labels[j]}, ${count} observations`;
      return `<td class="${css}">
        <button type="button" class="btn" data-row="${i}" data-col="${j}"
                aria-label="${esc(description)}">
          ${count}
        </button>
      </td>`;
    }).join('');

    return `<tr><th scope="row">${esc(labels[i])}</th>${cells}</tr>`;
  }).join('');

  $('#cm-table').innerHTML = `
    <table class="cm">
      <thead><tr><th class="corner">réel / prédit</th>${header}</tr></thead>
      <tbody>${body}</tbody>
    </table>`;

  showImage($('#roc-plot'), r.roc_image, 'Courbe ROC');
  $('#tree-box').hidden = !r.tree_image;
  if (r.tree_image) showImage($('#tree-plot'), r.tree_image, 'Arbre de décision');
  renderDepthCurve(r.depth_curve);
}

$('#cm-table').addEventListener('click', (event) => {
  const button = event.target.closest('button[data-row][data-col]');
  if (!button) return;

  const model = $('#eval-model').value;
  const { labels, matrix, examples } = state.trained[model].confusion_matrix;
  const i = Number(button.dataset.row);
  const j = Number(button.dataset.col);
  const rows = examples.cells[i][j];
  const total = matrix[i][j];

  const kind = i === j ? 'Prédiction correcte' : 'Erreur de classification';
  $('#cm-detail-title').textContent =
    `${kind} · classe réelle « ${labels[i]} », classe prédite « ${labels[j]} »`;

  $('#cm-detail-count').textContent =
    `${rows.length} observation(s) affichée(s) sur ${total}.`;

  const header = examples.columns
    .map(column => `<th scope="col">${esc(column)}</th>`)
    .join('');

  const body = rows.map(row => {
    const cells = row.map(value => `<td>${esc(value)}</td>`).join('');
    return `<tr>${cells}</tr>`;
  }).join('');

  $('#cm-detail-table').innerHTML = `
    <table>
      <thead><tr>${header}</tr></thead>
      <tbody>${body}</tbody>
    </table>`;

  $('#cm-detail').hidden = false;
  $('#cm-detail-title').focus();
});

function renderDepthCurve(d) {
  $('#depth-box').hidden = !d;
  if (!d) return;
  const best = d.depth[d.f1.indexOf(Math.max(...d.f1))];
  $('#depth-best').textContent = `meilleur F1 à la profondeur ${best}`;
  const line = (label, data, color, dash) => ({ label, data, borderColor: color, backgroundColor: color,
    borderWidth: 2.5, pointRadius: 2.5, tension: .3, borderDash: dash || [] });
  drawChart('depth-chart', {
    type: 'line',
    data: { labels: d.depth, datasets: [
      line('Accuracy', d.accuracy, COLORS.ink), line('Précision', d.precision, COLORS.num),
      line('Rappel', d.recall, COLORS.cat), line('F1', d.f1, COLORS.num, [6, 4]),
    ] },
    options: { maintainAspectRatio: false,
      plugins: { legend: { position: 'top', align: 'end', labels: { boxWidth: 22, boxHeight: 3 } } },
      scales: { x: { title: { display: true, text: "profondeur de l'arbre" }, grid: { display: false }, border: { display: false } },
                y: { grid: { color: COLORS.rule }, border: { display: false } } } },
  });
}
$('#eval-model').addEventListener('change', renderEval);

function hatchPattern() {
  const c = document.createElement('canvas'); c.width = c.height = 10;
  const g = c.getContext('2d');
  g.fillStyle = '#fff'; g.fillRect(0, 0, 10, 10);
  g.strokeStyle = '#0d2147'; g.lineWidth = 3.5;
  g.beginPath(); g.moveTo(-2, 12); g.lineTo(12, -2); g.moveTo(-7, 7); g.lineTo(7, -7); g.moveTo(3, 17); g.lineTo(17, 3); g.stroke();
  return g.createPattern(c, 'repeat');
}

$('#btn-compare').addEventListener('click', () => {
  const models = Object.keys(state.trained);
  if (!models.length) { toast('Entraînez au moins un modèle à l\'étape 4.', 'warn'); return; }
  const best = {};
  METRICS.forEach(([k]) => (best[k] = Math.max(...models.map((m) => state.trained[m].metrics[k] ?? -1))));
  $('#compare-table').innerHTML = `<table class="cmp"><thead><tr><th>Modèle</th>${METRICS.map(([, l]) => `<th>${l}</th>`).join('')}</tr></thead>
    <tbody>${models.map((m) => `<tr><td><strong>${MODEL_NAMES[m]}</strong></td>${METRICS.map(([k]) => {
      const v = state.trained[m].metrics[k];
      return `<td class="${v === best[k] && models.length > 1 ? 'best' : ''}">${v != null ? fmt(v) : '—'}</td>`;
    }).join('')}</tr>`).join('')}</tbody></table>`;

  $('#compare-box').hidden = false;
  const palette = { knn: COLORS.num, nb: COLORS.cat, c45: COLORS.ink, cart: hatchPattern(), mlp: '#5b8def' };
  drawChart('compare-chart', {
    type: 'bar',
    data: { labels: METRICS.map(([, l]) => l),
      datasets: models.map((m) => ({ label: MODEL_NAMES[m], data: METRICS.map(([k]) => state.trained[m].metrics[k]),
        backgroundColor: palette[m], borderRadius: 10, borderSkipped: false, barPercentage: .9, categoryPercentage: .8 })) },
    options: { maintainAspectRatio: false,
      plugins: { legend: { position: 'top', align: 'end', labels: { boxWidth: 22, boxHeight: 10, useBorderRadius: true, borderRadius: 5 } } },
      scales: { y: { min: 0, max: 1, grid: { color: COLORS.rule }, border: { display: false } }, x: { grid: { display: false }, border: { display: false } } } },
  });
});

PAGE.init = () => {
  fillModelSelect($('#eval-model'));
  const asked = new URLSearchParams(location.search).get('model');
  if (asked && state.trained[asked]) $('#eval-model').value = asked;
  renderEval();
};

$('#btn-cv').addEventListener('click', () => run(async () => {
  const models = Object.keys(state.trained);
  if (!models.length) throw new Error('Entraînez au moins un modèle à l\'étape 4.');
  const { results } = await API.crossValidate(models);
  const names = Object.keys(results);
  const best = Math.max(...names.map((m) => results[m].accuracy_mean));
  const pm = (mu, sd) => `${fmt(mu)} <span class="muted">± ${fmt(sd)}</span>`;
  $('#cv-table').innerHTML = `<table class="cmp"><thead><tr><th>Modèle</th><th>Accuracy</th><th>F1</th><th>Accuracy de chaque pli</th></tr></thead>
    <tbody>${names.map((m) => { const r = results[m]; return `<tr><td><strong>${MODEL_NAMES[m]}</strong></td>
      <td class="${r.accuracy_mean === best && names.length > 1 ? 'best' : ''}">${pm(r.accuracy_mean, r.accuracy_std)}</td>
      <td>${pm(r.f1_mean, r.f1_std)}</td>
      <td class="muted">${r.accuracy_scores.map((v) => fmt(v, 2)).join(' · ')}</td></tr>`; }).join('')}</tbody></table>`;
  $('#cv-box').hidden = false;
}));
