const num = (id) => +$(id).value;

function collectParams(model) {
  switch (model) {
    case 'knn':  return { k: num('#knn-k'), metric: 'euclidean', weights: $('#knn-weights').value };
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
                               metric: 'euclidean', weights: $('#knn-weights').value });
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

PAGE.init = () => Object.keys(state.trained).forEach(renderModelResult);
