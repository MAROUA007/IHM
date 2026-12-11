const undoButton = $('#btn-undo');

const journalEntries = {
  types: ['Types optimisés', 'btn-types'],
  convert_types: ['Types convertis', 'btn-convert-types'],
  drop_attributes: ['Attributs retirés', 'btn-drop'],
  duplicates: ['Doublons supprimés', 'btn-dups'],
  standardize: ['Catégories harmonisées', 'btn-std-apply'],
  split: ['Jeu coupé en train et test', 'btn-split'],
  missing: ['Valeurs manquantes complétées', 'btn-missing'],
  outliers: ['Outliers traités', 'btn-outliers'],
  encoding: ['Catégories encodées', 'btn-encode'],
  normalization: ['Attributs normalisés', 'btn-norm'],
};

function renderLog() {
  $('#log-count').textContent = state.log.length;
  $('#pipeline-log').innerHTML = state.log.length
    ? state.log.map((l, i) => `<li><span class="n">${i + 1}</span><div><strong>${esc(l.label)}</strong><span class="m">${esc(l.msg)}</span></div></li>`).join('')
    : '<li class="nothing">Rien pour l\'instant. Chaque traitement appliqué s\'ajoute ici, dans l\'ordre.</li>';
  $$('.step').forEach((s) => s.classList.remove('done'));
  state.log.forEach((l) => l.btn && document.getElementById(l.btn)?.closest('.step')?.classList.add('done'));
}

const POST_SPLIT = ['missing', 'outliers', 'encoding', 'normalization'];
const num = (v) => (typeof v === 'number' ? v.toLocaleString('fr-FR', { maximumFractionDigits: 2 }) : v);

async function step(btn, name, label, params = {}) {
  const res = await API.preprocess(name, params);

    undoButton.disabled = false;
  const loggedStep = res.history_step || name;
  if (name === 'split') { state.split = true; state.splitInfo = { n_train: res.n_train, n_test: res.n_test }; }
  if (res.models_invalidated || POST_SPLIT.includes(name) || name === 'split') { state.trained = {}; state.tuned = {}; }
    state.log.push({
    step: loggedStep,
    label,
    msg: res.message || 'Fait.',
    btn: btn.id,});

  applyInfo(res);
  renderLog();
  toast(`${label}. ${res.message || ''}`);
  return res;
}

$('#btn-numtext').addEventListener('click', () => run(async () => {
  const { columns } = await API.numericText();
  $('#numtext-result').innerHTML = columns.length
    ? `<div class="table-wrap detect"><table><thead><tr><th></th><th>Attribut</th><th>Lu comme nombre</th><th>Exemples</th><th>Non convertibles (deviendront manquants)</th></tr></thead><tbody>
      ${columns.map((c) => `<tr><td><input type="checkbox" class="numtext" value="${esc(c.column)}" checked></td>
        <td><strong>${esc(c.column)}</strong></td><td class="num">${num(c.percent_numeric)} %</td>
        <td class="ex">${c.examples.map((x) => `${esc(x.before)} → ${esc(num(x.after))}`).join('<br>') || '—'}</td>
        <td class="${c.n_invalid ? 'warn' : ''}">${c.n_invalid ? `${c.n_invalid} : ${c.invalid_examples.map((v) => `« ${esc(v)} »`).join(', ')}` : 'aucun'}</td></tr>`).join('')}
      </tbody></table></div><button class="btn primary" id="btn-numtext-apply">Convertir les attributs cochés</button>`
    : '<p class="inline-note">Aucun attribut texte qui soit en fait numérique.</p>';
  $('#btn-numtext-apply')?.addEventListener('click', (e) => run(async () => {
    const cols = $$('.numtext:checked').map((c) => c.value);
    if (!cols.length) throw new Error('Cochez au moins un attribut.');
    await step(e.target, 'numeric_text', 'Nombres en texte convertis', { columns: cols });
    $('#numtext-result').innerHTML = '';
  }));
}));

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

const conversionKinds = [
  ['int', 'Entier'],
  ['float', 'Décimal'],
  ['str', 'Texte'],
  ['category', 'Catégorie'],
  ['bool', 'Booléen'],
  ['datetime', 'Date'],
];

const conversionRows = $('#type-conversion-rows');
const conversionButton = $('#btn-convert-types');
const conversionHelp = $('#type-conversion-help');

let typeRequest = 0;

function updateConversionButton() {
  const checked = [...conversionRows.querySelectorAll('input:checked')];
  const ready = checked.every(input => input.closest('tr').querySelector('select').value);

  conversionButton.disabled = checked.length === 0 || !ready;
  conversionButton.textContent = checked.length
    ? `Convertir ${checked.length} colonne${checked.length > 1 ? 's' : ''}`
    : 'Convertir la sélection';
}

function renderTypeRows(columns, locked) {
  conversionRows.replaceChildren();

  for (const { name, dtype, allowed } of columns) {
    const row = conversionRows.insertRow();

    const label = document.createElement('label');
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.value = name;
    checkbox.disabled = locked;
    label.append(checkbox, document.createTextNode(` ${name}`));
    row.insertCell().append(label);

    row.insertCell().textContent = dtype;

    const select = document.createElement('select');
    select.setAttribute('aria-label', `Nouveau type pour ${name}`);
    select.add(new Option('Choisir un type…', ''));

    const possible = conversionKinds.filter(([value]) => !allowed || allowed.includes(value));
    for (const [value, title] of possible) {
      select.add(new Option(title, value));
    }
    if (!possible.length) {
      checkbox.disabled = true;
      select.options[0].text = 'Aucune conversion possible';
    }

    select.disabled = true;
    row.insertCell().append(select);
  }

  conversionHelp.textContent = locked
    ? 'La conversion des types se fait avant la séparation train/test.'
    : 'Cochez les colonnes à modifier, puis choisissez un type pour chacune.';

  if (!columns.length) {
    conversionHelp.textContent = 'Aucune colonne disponible pour la conversion.';
  }

  updateConversionButton();
}

async function refreshConversionTypes() {
  const requestId = ++typeRequest;
  conversionRows.replaceChildren();
  updateConversionButton();

  if (!state.columns?.length) {
    conversionHelp.textContent = 'Importez un dataset pour afficher ses colonnes.';
    return;
  }

  try {
    const data = await API.columnTypes();
    if (!Array.isArray(data.columns)) throw new Error('Impossible de charger les types.');

    // Une réponse plus ancienne peut arriver après un nouvel import ou une annulation.
    if (requestId === typeRequest) renderTypeRows(data.columns, data.locked);
  } catch (err) {
    if (requestId === typeRequest) conversionHelp.textContent = err.message;
  }
}

conversionRows.addEventListener('change', (event) => {
  if (event.target.matches('input[type="checkbox"]')) {
    const select = event.target.closest('tr').querySelector('select');
    select.disabled = !event.target.checked;
  }
  updateConversionButton();
});

conversionButton.addEventListener('click', () => run(async () => {
  const checked = [...conversionRows.querySelectorAll('input:checked')];
  const types = Object.fromEntries(checked.map(input => [
    input.value,
    input.closest('tr').querySelector('select').value,
  ]));

  if (!checked.length || Object.values(types).some(kind => !kind)) {
    throw new Error('Choisissez un type pour chaque colonne cochée.');
  }

  await step(conversionButton, 'convert_types', 'Types convertis', { types });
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
  const t = $('#split-target').value;
  if (!t) throw new Error('Choisissez la colonne à prédire.');
  if (t !== state.target) {
    const res = await API.setTarget(t);
    state.target = t;
    applyInfo(res);
  }
  await step(e.target, 'split', 'Jeu coupé en train et test', {
    train_ratio: +$('#split-ratio').value / 100,
    random_state: +$('#split-seed').value,
    stratify: $('#split-stratify').checked,
  });
}));

$('#btn-missing').addEventListener('click', (e) => run(() => step(e.target, 'missing', 'Valeurs manquantes complétées', {
  numeric_strategy: $('#miss-num').value, categorical_strategy: $('#miss-cat').value,
})));
$('#btn-outliers').addEventListener('click', (e) => run(async () => {
  await step(e.target, 'outliers', 'Outliers traités', {
    method: $('#out-method').value, factor: +$('#out-factor').value,
    columns: $$('#out-cols option:checked').map((o) => o.value),
    max_drop_percent: +$('#out-max-drop').value,
  });
  $('#out-preview').innerHTML = '';
}));
$('#btn-out-preview').addEventListener('click', () => run(async () => {
  const r = await API.outliersPreview(+$('#out-factor').value, $$('#out-cols option:checked').map((o) => o.value));
  const limit = +$('#out-max-drop').value;
  $('#out-preview').innerHTML = r.columns.length
    ? `<p class="inline-note"><strong>${r.rows_with_outliers} ligne(s)</strong> du train ont au moins un outlier, soit ${num(r.percent_rows)} %.
        ${r.percent_rows > limit ? `<span class="warn">Les supprimer dépasserait la limite de ${limit} % : préférez « ramener aux bornes ».</span>` : ''}</p>
      <table><thead><tr><th>Attribut</th><th>Q1</th><th>Q3</th><th>Borne basse</th><th>Borne haute</th><th>Train</th><th>Test</th><th>Valeurs hors bornes (train)</th></tr></thead><tbody>
      ${r.columns.map((c) => `<tr><td><strong>${esc(c.column)}</strong></td>${[c.q1, c.q3, c.low, c.high].map((v) => `<td class="num">${num(v)}</td>`).join('')}
        <td class="num">${c.n_train} (${num(c.percent_train)} %)</td><td class="num">${c.n_test ?? '—'}</td>
        <td class="ex">${c.examples.map(num).join(', ') || '—'}</td></tr>`).join('')}
      </tbody></table>`
    : '<p class="inline-note">Aucun attribut numérique.</p>';
}));

function postCols(kind) {
  const cols = state.split && state.post ? state.post[kind] : state[kind];
  return (cols || []).filter((c) => c !== state.target);
}

function renderMissingInfo() {
  const p = state.post;
  $('#miss-info').textContent = state.split && p
    ? (p.missing_train + p.missing_test
      ? `Encore ${p.missing_train} valeur(s) manquante(s) dans le train et ${p.missing_test} dans le test (${p.missing_columns.join(', ')}).`
      : 'Plus aucune valeur manquante dans le train ni dans le test.')
    : '';
}

function renderEncodingTable() {
  const cats = postCols('categorical');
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

undoButton.addEventListener('click', () => run(async () => {
  undoButton.disabled = true;

  try {
    const res = await API.preprocess('undo');

    // On conserve les détails des entrées encore présentes dans le journal.
    const previousLog = state.log.slice(0, -1);

    state.log = res.history_steps.map((name, index) => {
      const previous = previousLog[index];
      if (previous?.step === name) return previous;

      const [label, btn] = journalEntries[name] || [
        name.replace(/[_-]/g, ' '),
        null,
      ];
      return { step: name, label, msg: '', btn };
    });

    Object.assign(state, {
      split: res.split,
      splitInfo: res.split
        ? { n_train: res.n_train, n_test: res.n_test }
        : null,
      trained: {},
      tuned: {},
    });

    applyInfo(res);
    renderLog();

    ['#types-result', '#suggest-list', '#std-table'].forEach((selector) => {
      $(selector).innerHTML = '';
    });
    $('#std-actions').hidden = true;

    undoButton.disabled = !res.can_undo;
    toast(res.message);
  } catch (err) {
    undoButton.disabled = false;
    throw err;
  }
}));


$('#btn-reset').addEventListener('click', () => run(async () => {
  if (!confirm('Revenir au fichier importé ? Tous les traitements seront annulés.')) return;
  const res = await API.preprocess('reset');

  undoButton.disabled = true;
  Object.assign(state, { split: false, splitInfo: null, post: null, trained: {}, tuned: {}, log: [] });

  applyInfo(res);
  renderLog();
  ['#types-result', '#suggest-list', '#std-table', '#numtext-result', '#out-preview'].forEach((s) => ($(s).innerHTML = ''));
  $('#std-actions').hidden = true;
  toast('Traitements annulés. Le jeu est revenu à son état importé.');
}));

PAGE.refresh = () => {
  const feat = (arr) => arr.filter((c) => c !== state.target);
  refreshConversionTypes();
  fillSelect($('#drop-manual'), feat(state.columns));
  fillSelect($('#std-col'), state.categorical);
  fillSelect($('#out-cols'), postCols('numeric'));
  fillSelect($('#split-target'), state.columns, { placeholder: 'choisir une colonne' });
  $('#split-target').value = state.target || '';
  renderEncodingTable();
  renderMissingInfo();
};
PAGE.onOverview = (o) => {
  $('#dup-count').textContent = o.duplicates.count ? `${o.duplicates.count} copie(s)` : 'aucun';
  renderDuplicates($('#dup-preview'), o.duplicates);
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
