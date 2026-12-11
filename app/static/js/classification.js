const num = (id) => +$(id).value;

function collectParams(model) {
  switch (model) {
    case 'knn':  return { k: num('#knn-k'), metric: $('#knn-metric').value, weights: $('#knn-weights').value };
    case 'nb':   return { variant: $('#nb-type').value, smoothing: num('#nb-smoothing') };
    case 'c45':  return { max_depth: num('#c45-depth') || null, min_samples_split: num('#c45-min-split'),
                          min_gain_ratio: num('#c45-min-gain'), pruning: $('#c45-prune').checked };
    case 'cart': return { criterion: $('#cart-criterion').value, max_depth: num('#cart-depth') || null,
                          min_samples_split: num('#cart-min-split'), min_samples_leaf: num('#cart-min-leaf') };
    case 'mlp':  return { hidden_layers: $('#mlp-layers').value.trim(), activation: $('#mlp-activation').value,
                          solver: $('#mlp-solver').value, learning_rate: num('#mlp-lr'), alpha: num('#mlp-alpha'),
                          max_iter: num('#mlp-iter'), early_stopping: $('#mlp-early').checked };
  }
}

function renderModelResult(model) {
  const m = state.trained[model].metrics;
  $(`#res-${model}`).innerHTML = `<div><b>${pct(m.accuracy)}</b>accuracy</div><div><b>${fmt(m.f1)}</b>F1</div>
    <div><b>${m.roc_auc != null ? fmt(m.roc_auc) : '—'}</b>ROC AUC</div>
    <a class="btn small" href="/evaluation/?model=${model}">Voir le détail</a>`;
  if (model === 'mlp') renderLossCurve(state.trained[model]);
}

function renderLossCurve(r) {
  const curve = r.loss_curve || [];
  $('#loss-box').hidden = !curve.length;
  $('#loss-note').textContent = '';
  if (!r.n_iter) return;
  $('#loss-note').textContent = r.converged
    ? `Convergence atteinte en ${r.n_iter} itérations.`
    : `Pas de convergence après ${r.n_iter} itérations : augmentez le nombre maximum d'itérations.`;
  if (!curve.length) return;  // solveur L-BFGS : pas de courbe
  drawChart('loss-chart', {
    type: 'line',
    data: { labels: curve.map((_, i) => i + 1), datasets: [{ data: curve, borderColor: COLORS.num, borderWidth: 2.5,
      pointRadius: 0, tension: .3 }] },
    options: { maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: 'itération (epoch)' }, grid: { display: false }, border: { display: false } },
                y: { title: { display: true, text: 'loss (entropie croisée)' }, grid: { color: COLORS.rule }, border: { display: false } } } },
  });
}

$$('[data-train]').forEach((btn) => btn.addEventListener('click', () => run(async () => {
  if (!state.target) throw new Error('Définissez d\'abord la colonne cible, à l\'étape Importer.');
  if (!state.split) throw new Error('Coupez d\'abord le jeu en train et test, à l\'étape Prétraiter.');
  const model = btn.dataset.train;
  if (model === 'knn' && num('#knn-k') < 1) throw new Error('k doit valoir au moins 1.');
  const res = await API.train(model, collectParams(model));
  state.trained[model] = res;
  saveState();
  renderModelResult(model);
  updateStatus();
  toast(`${MODEL_NAMES[model]} entraîné. Accuracy sur le test : ${pct(res.metrics.accuracy)}.`);
})));

$('#btn-kcurve').addEventListener('click', () => run(async () => {
  if (!state.split) throw new Error('Coupez d\'abord le jeu en train et test.');
  const kmin = num('#knn-kmin'), kmax = num('#knn-kmax');
  if (kmin >= kmax) throw new Error('k minimum doit être plus petit que k maximum.');
  const r = await API.kCurve({ k_min: kmin, k_max: kmax, odd_only: $('#knn-odd').checked,
                               metric: $('#knn-metric').value, weights: $('#knn-weights').value });
  drawChart('kcurve-chart', {
    type: 'line',
    data: { labels: r.k, datasets: [{ data: r.accuracy, borderColor: COLORS.num, borderWidth: 3, tension: .35,
      pointRadius: r.k.map((k) => (k === r.best_k ? 7 : 3)),
      pointBackgroundColor: r.k.map((k) => (k === r.best_k ? COLORS.ink : COLORS.num)),
      pointBorderColor: r.k.map((k) => (k === r.best_k ? COLORS.ink : COLORS.num)) }] },
    options: { maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: 'k' }, grid: { display: false }, border: { display: false } },
                y: { title: { display: true, text: 'accuracy moyenne (validation croisée sur le train)' }, grid: { color: COLORS.rule }, border: { display: false } } } },
  });
  $('#kcurve-best').innerHTML = `<span>Meilleur résultat pour <strong>k = ${r.best_k}</strong>.</span>
    <button class="btn small" id="btn-use-k">Utiliser k = ${r.best_k}</button>`;
  $('#btn-use-k').onclick = () => { $('#knn-k').value = r.best_k; toast(`k réglé sur ${r.best_k}.`); };
}));

$('#nb-type').addEventListener('change', (e) => {
  $('#nb-smoothing').value = e.target.value === 'categorical' ? 1 : 1e-9;
});

PAGE.init = () => {
  Object.keys(state.trained).forEach(renderModelResult);
  Object.entries(state.tuned || {}).forEach(([m, r]) => renderTuning(m, r));
};

const PARAM_LABELS = {
  k: 'k', weights: 'vote', metric: 'distance', smoothing: 'lissage', max_depth: 'profondeur max',
  min_samples_split: 'min. pour diviser', min_gain_ratio: 'gain min.', min_samples_leaf: 'min. par feuille',
  criterion: 'critère', hidden_layers: 'couches cachées', activation: 'activation', alpha: 'régularisation L2',
};
const VALUE_LABELS = { uniform: 'égal', distance: 'pondéré', euclidean: 'euclidienne', manhattan: 'Manhattan',
  gini: 'Gini', entropy: 'entropie', relu: 'ReLU', tanh: 'tanh', logistic: 'sigmoïde' };

function describeParams(p) {
  return Object.entries(p).filter(([k]) => PARAM_LABELS[k])
    .map(([k, v]) => `${PARAM_LABELS[k]} : <b>${esc(v === null ? 'sans limite' : VALUE_LABELS[v] ?? v)}</b>`).join(' · ');
}

function applyParams(model, p) {
  const set = (id, v) => { if ($(id) && v !== undefined) $(id).value = v; };
  if (model === 'knn') { set('#knn-k', p.k); set('#knn-weights', p.weights); set('#knn-metric', p.metric); }
  if (model === 'nb') { set('#nb-type', p.variant); set('#nb-smoothing', p.smoothing); }
  if (model === 'c45') {
    set('#c45-depth', p.max_depth ?? 0); set('#c45-min-split', p.min_samples_split);
    set('#c45-min-gain', p.min_gain_ratio); $('#c45-prune').checked = !!p.pruning;
  }
  if (model === 'cart') {
    set('#cart-criterion', p.criterion); set('#cart-depth', p.max_depth ?? 0);
    set('#cart-min-split', p.min_samples_split); set('#cart-min-leaf', p.min_samples_leaf);
  }
  if (model === 'mlp') {
    set('#mlp-layers', p.hidden_layers); set('#mlp-activation', p.activation); set('#mlp-solver', p.solver);
    set('#mlp-lr', p.learning_rate); set('#mlp-alpha', p.alpha); set('#mlp-iter', p.max_iter);
    if ($('#mlp-early')) $('#mlp-early').checked = !!p.early_stopping;
  }
}

function renderTuning(model, r) {
  const sd = (v) => (v * 100).toFixed(1).replace('.', ',');
  $(`#tune-${model}`).innerHTML = `
    <div class="tune-best">
      <div class="tune-score"><b>${pct(r.best_score)}</b><span>± ${sd(r.best_std)} pts · validation croisée ${r.folds} plis sur le train</span></div>
      <p class="tune-params">${describeParams(r.best_params)}</p>
      <button class="btn primary small" data-use="${model}">Utiliser et entraîner</button>
    </div>
    <details class="tune-top"><summary>Voir les ${r.top.length} meilleures combinaisons</summary>
      <table><thead><tr><th>#</th><th>Paramètres</th><th>Accuracy</th></tr></thead><tbody>
      ${r.top.map((t, i) => `<tr><td>${i + 1}</td><td>${describeParams(t.params)}</td><td class="num">${pct(t.mean)} ± ${sd(t.std)}</td></tr>`).join('')}
      </tbody></table></details>
    <p class="muted small">${r.n_combinations} combinaisons testées en ${String(r.seconds).replace('.', ',')} s.
      Grille : ${esc(r.grid)}. Le test n'est pas utilisé : il reste pour la note finale.</p>`;
  $(`[data-use="${model}"]`).onclick = () => {
    applyParams(model, r.best_params);
    $(`[data-train="${model}"]`).click();
  };
}

$$('[data-tune]').forEach((btn) => btn.addEventListener('click', () => run(async () => {
  if (!state.split) throw new Error('Coupez d\'abord le jeu en train et test, à l\'étape Prétraiter.');
  const model = btn.dataset.tune;
  btn.disabled = true;
  btn.textContent = 'Recherche en cours…';
  try {
    const r = await API.tune(model);
    state.tuned = { ...(state.tuned || {}), [model]: r };
    saveState();
    renderTuning(model, r);
    toast(`${MODEL_NAMES[model]} : meilleure combinaison à ${pct(r.best_score)} en validation croisée.`);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Trouver les meilleurs paramètres';
  }
})));
