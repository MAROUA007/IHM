function renderLog() {
  $('#log-count').textContent = state.log.length;
  $('#pipeline-log').innerHTML = state.log.length
    ? state.log.map((l, i) => `<li><span class="n">${i + 1}</span><div><strong>${esc(l.label)}</strong><span class="m">${esc(l.msg)}</span></div></li>`).join('')
    : '<li class="nothing">Rien pour l\'instant. Chaque traitement appliqué s\'ajoute ici, dans l\'ordre.</li>';
  $$('.step').forEach((s) => s.classList.remove('done'));
  state.log.forEach((l) => l.btn && document.getElementById(l.btn)?.closest('.step')?.classList.add('done'));
}

async function step(btn, name, label, params = {}) {
  const res = await API.preprocess(name, params);
  if (name === 'split') { state.split = true; state.splitInfo = { n_train: res.n_train, n_test: res.n_test }; }
  state.log.push({ label, msg: res.message || 'Fait.', btn: btn.id });
  applyInfo(res);
  renderLog();
  toast(`${label}. ${res.message || ''}`);
  return res;
}

$('#btn-types').addEventListener('click', (e) => run(async () => {
  const res = await step(e.target, 'types', 'Types optimisés');
  const d = res.details;
  if (!d) return;
  $('#types-result').innerHTML = `<p class="diff">${d.memory_before_kb} Ko devenus ${d.memory_after_kb} Ko,
    <span class="gain">${(100 - (d.memory_after_kb / d.memory_before_kb) * 100).toFixed(0)} % de mémoire en moins</span></p>
    <div class="table-wrap"><table><thead><tr><th>Attribut</th><th>Avant</th><th>Après</th></tr></thead><tbody>
    ${d.changes.map((c) => `<tr><td>${esc(c.column)}</td><td>${esc(c.before)}</td><td><strong>${esc(c.after)}</strong></td></tr>`).join('')}
    </tbody></table></div>`;
}));

$('#btn-analyze').addEventListener('click', () => run(async () => {
  const res = await API.preprocess('analyze', {
    empty_threshold: +$('#th-empty').value,
    constant_threshold: +$('#th-const').value,
    corr_threshold: +$('#th-corr').value,
  });
  const s = res.suggestions || [];
  $('#suggest-list').innerHTML = s.length
    ? `<div class="suggest">${s.map((x) => `<label><input type="checkbox" class="sug" value="${esc(x.column)}" checked>
        <strong>${esc(x.column)}</strong><span class="hint" style="margin:0">${esc(x.detail)}</span><span class="why">${esc(x.reason)}</span></label>`).join('')}</div>`
    : '<div class="empty">Aucun attribut suspect avec ces seuils.</div>';
}));
$('#btn-drop').addEventListener('click', (e) => run(async () => {
  const cols = [...new Set([...$$('.sug:checked').map((c) => c.value), ...$$('#drop-manual option:checked').map((o) => o.value)])];
  if (!cols.length) throw new Error('Cochez ou sélectionnez au moins un attribut à retirer.');
  if (!confirm(`Retirer ${cols.join(', ')} ?`)) return;
  await step(e.target, 'drop_attributes', 'Attributs retirés', { columns: cols });
  $('#suggest-list').innerHTML = '';
}));

$('#btn-dups').addEventListener('click', (e) => run(() => step(e.target, 'duplicates', 'Doublons supprimés', { keep: $('#dup-keep').value })));

$('#btn-std-load').addEventListener('click', () => run(async () => {
  const c = $('#std-col').value;
  if (!c) throw new Error('Le jeu ne contient aucun attribut catégoriel.');
  const r = await API.categories(c);
  $('#std-table').innerHTML = `<table><thead><tr><th>Modalité</th><th>Effectif</th><th>Écrire à la place</th></tr></thead><tbody>
    ${r.values.map((v) => `<tr><td>« ${esc(v.value)} »</td><td class="num">${v.count}</td>
      <td><input type="text" class="std-input" data-orig="${esc(v.value)}" value="${esc(v.value)}"></td></tr>`).join('')}
    </tbody></table>`;
  $$('.std-input').forEach((i) => i.addEventListener('input', () => i.classList.toggle('changed', i.value !== i.dataset.orig)));
  $('#std-actions').hidden = false;
}));
$('#btn-std-apply').addEventListener('click', (e) => run(async () => {
  const mapping = {};
  $$('.std-input').forEach((i) => { if (i.value !== i.dataset.orig) mapping[i.dataset.orig] = i.value.trim(); });
  if (!Object.keys(mapping).length) throw new Error('Modifiez au moins une modalité avant d\'appliquer.');
  const column = $('#std-col').value;
  await step(e.target, 'standardize', `Fautes corrigées dans ${column}`, { column, mapping });
  $('#btn-std-load').click();
}));

function updateSplitPreview() {
  const v = +$('#split-ratio').value;
  $('#split-ratio-val').textContent = `Train ${v} %`;
  $('#split-test-val').textContent = `Test ${100 - v} %`;
  $('#split-preview').innerHTML = ticks(50, Math.round(v / 2));
}
$('#split-ratio').addEventListener('input', updateSplitPreview);
$('#btn-split').addEventListener('click', (e) => run(async () => {
  if (!state.target) throw new Error('Définissez d\'abord la colonne cible, à l\'étape Importer.');
  state.trained = {};
  await step(e.target, 'split', 'Jeu coupé en train et test', {
    train_ratio: +$('#split-ratio').value / 100,
    random_state: +$('#split-seed').value,
    stratify: $('#split-stratify').checked,
  });
}));

$('#btn-missing').addEventListener('click', (e) => run(() => step(e.target, 'missing', 'Valeurs manquantes complétées', {
  numeric_strategy: $('#miss-num').value, categorical_strategy: $('#miss-cat').value,
})));
$('#btn-outliers').addEventListener('click', (e) => run(() => step(e.target, 'outliers', 'Outliers traités', {
  method: $('#out-method').value, factor: +$('#out-factor').value,
  columns: $$('#out-cols option:checked').map((o) => o.value),
})));

function renderEncodingTable() {
  const cats = state.categorical.filter((c) => c !== state.target);
  $('#enc-table').innerHTML = cats.length
    ? `<table><thead><tr><th>Attribut catégoriel</th><th>Encodage</th></tr></thead><tbody>
      ${cats.map((c) => `<tr><td>${esc(c)}</td><td><select class="enc-sel" data-col="${esc(c)}">
        <option value="onehot">One-Hot, sans ordre</option><option value="label">Label, catégories ordonnées</option></select></td></tr>`).join('')}
      </tbody></table>`
    : '<div class="empty">Plus aucun attribut catégoriel à encoder.</div>';
}
$('#btn-encode').addEventListener('click', (e) => run(() => {
  const encodings = {};
  $$('.enc-sel').forEach((s) => (encodings[s.dataset.col] = s.value));
  return step(e.target, 'encoding', 'Catégories encodées', { encodings });
}));
$('#btn-norm').addEventListener('click', (e) => run(() => step(e.target, 'normalization', 'Attributs normalisés', { method: $('#norm-method').value })));

$('#btn-reset').addEventListener('click', () => run(async () => {
  if (!confirm('Revenir au fichier importé ? Tous les traitements seront annulés.')) return;
  const res = await API.preprocess('reset');
  Object.assign(state, { split: false, splitInfo: null, trained: {}, log: [] });
  applyInfo(res);
  renderLog();
  ['#types-result', '#suggest-list', '#std-table'].forEach((s) => ($(s).innerHTML = ''));
  $('#std-actions').hidden = true;
  toast('Traitements annulés. Le jeu est revenu à son état importé.');
}));

PAGE.refresh = () => {
  const feat = (arr) => arr.filter((c) => c !== state.target);
  fillSelect($('#drop-manual'), feat(state.columns));
  fillSelect($('#std-col'), state.categorical);
  fillSelect($('#out-cols'), feat(state.numeric));
  renderEncodingTable();
};
PAGE.init = () => {
  renderLog();
  updateSplitPreview();
};

$('#btn-download').addEventListener('click', () => run(async () => {
  const { blob, filename } = await API.downloadCsv();
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  toast(state.split ? `Téléchargé : ${filename} (train et test, colonne « ensemble »).` : `Téléchargé : ${filename}.`);
}));
