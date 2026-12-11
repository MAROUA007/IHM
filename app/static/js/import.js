let selectedFile = null;
const dz = $('#dropzone'), fileInput = $('#file-input');

function selectFile(f) {
  const ext = f.name.split('.').pop().toLowerCase();
  if (!['csv', 'xlsx', 'xls', 'arff'].includes(ext)) { toast('Ce format n\'est pas pris en charge. Choisissez un CSV, un Excel ou un ARFF.', 'error'); return; }
  selectedFile = f;
  $('#file-name').textContent = `${f.name}, ${(f.size / 1024).toFixed(1)} Ko`;
  $('#btn-upload').disabled = false;
  $('#sheet-field').hidden = true;
  $('#sheet-select').innerHTML = '';
  if (ext === 'xlsx' || ext === 'xls') loadSheets(f);
}

async function loadSheets(f) {
  await run(async () => {
    const { sheets = [] } = await API.sheets(f);
    if (f !== selectedFile) return;
    fillSelect($('#sheet-select'), sheets);
    $('#sheet-field').hidden = sheets.length < 2;
  });
}
dz.addEventListener('click', () => fileInput.click());
dz.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) selectFile(fileInput.files[0]);
  fileInput.value = '';
});
dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('over'); });
dz.addEventListener('dragleave', () => dz.classList.remove('over'));
dz.addEventListener('drop', (e) => {
  e.preventDefault(); dz.classList.remove('over');
  if (e.dataTransfer.files[0]) selectFile(e.dataTransfer.files[0]);
});

function readOptions() {
  return {
    sep: 'auto', decimal: '.', encoding: 'utf-8',
    na_values: '?, NA, N/A, null, -', header: 'true',
    sheet: $('#sheet-select').value || '',
  };
}

$('#btn-upload').addEventListener('click', () => run(async () => {
  const res = await API.upload(selectedFile, readOptions());
  resetState({ loaded: true, file: res.filename + (res.sheet ? ` (feuille ${res.sheet})` : '') });
  $('#fp-bars').innerHTML = '';
  $('#target-select').value = '';
  applyInfo(res);
  $('#import-result').hidden = false;
  $('#target-warn').hidden = true;
  toast(`Fichier importé : ${res.shape[0]} lignes, ${res.shape[1]} colonnes.`);
}));

function labelTargetOptions() {
  $$('#target-select option').forEach((opt) => {
    const d = state.dtypes.find((x) => x.column === opt.value);
    if (d) opt.textContent = `${d.column} (${d.unique} valeur${d.unique > 1 ? 's' : ''} distincte${d.unique > 1 ? 's' : ''})`;
  });
}

function targetHint() {
  const c = $('#target-select').value, d = state.dtypes.find((x) => x.column === c), w = $('#target-warn');
  if (!d) { w.hidden = true; return; }
  if (d.unique > 20) {
    w.textContent = `${c} a ${d.unique} valeurs distinctes. Une classe en a en général peu : vérifiez que c'est bien la colonne à prédire.`;
    w.hidden = false;
  } else if (d.non_null < state.shape[0]) {
    w.textContent = `${c} a ${state.shape[0] - d.non_null} valeurs manquantes : ces lignes ne pourront pas servir à l'apprentissage.`;
    w.hidden = false;
  } else w.hidden = true;
}
$('#target-select').addEventListener('change', targetHint);

$('#btn-target').addEventListener('click', () => run(async () => {
  const t = $('#target-select').value;
  if (!t) throw new Error('Choisissez la colonne à prédire.');
  const res = await API.setTarget(t);
  state.target = t;
  state.trained = {};
  state.tuned = {};
  applyInfo(res);
  toast(`Cible définie : ${t}${res.classes ? `, ${res.classes.length} classes` : ''}.`);
  $('#target-warn').hidden = true;
}));

PAGE.refresh = () => {
  fillSelect($('#target-select'), state.columns, { placeholder: 'choisir une colonne' });
  $('#target-select').value = state.target || '';
  labelTargetOptions();
};
PAGE.onOverview = labelTargetOptions;
PAGE.init = () => {
  if (!state.loaded) return;
  $('#file-name').textContent = `Fichier actuel : ${state.file}`;
  $('#import-result').hidden = false;
};
