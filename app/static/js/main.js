async function parseResponse(res) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.error) throw new Error(data.error || `Erreur ${res.status}`);
  return data;
}

async function getJSON(url) {
  return parseResponse(await fetch(url));
}

async function postJSON(url, data) {
  return parseResponse(await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  }));
}

async function postForm(url, formData) {
  return parseResponse(await fetch(url, { method: "POST", body: formData }));
}

const $  = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

const MODEL_NAMES = { knn: 'KNN', nb: 'Naïve Bayes', c45: 'C4.5', cart: 'CART', mlp: 'Réseau de neurones' };
const METRICS = [
  ['accuracy', 'Accuracy'], ['precision', 'Précision'], ['recall', 'Rappel'], ['f1', 'F1-score'], ['roc_auc', 'ROC AUC'],
];
const COLORS = { ink: '#0d2147', num: '#2f6fdf', cat: '#8ccbf7', muted: '#7a7a7a', rule: '#ececec' };
const ticks = (n, on) => '<i class="on"></i>'.repeat(Math.max(0, Math.min(n, on))) + '<i></i>'.repeat(Math.max(0, n - on));

const PAGE = {};

const STATE_KEY = 'dm-ui-state';
const DEFAULT_STATE = {
  loaded: false, file: null, shape: null,
  columns: [], numeric: [], categorical: [], dtypes: [],
  target: null, split: false, splitInfo: null, post: null,
  trained: {}, tuned: {},
  log: [],
};
const state = Object.assign(structuredClone(DEFAULT_STATE), readState());
const charts = {};

function readState() {
  try { return JSON.parse(sessionStorage.getItem(STATE_KEY) || '{}'); }
  catch { return {}; }
}
function saveState() {
  try { sessionStorage.setItem(STATE_KEY, JSON.stringify(state)); }
  catch (e) { console.warn("Impossible de sauvegarder l'état de l'interface.", e); }
}
function resetState(extra = {}) {
  Object.assign(state, structuredClone(DEFAULT_STATE), extra);
  saveState();
  saveOverviewCache(null);
}

const OVERVIEW_KEY = 'dm-overview-cache';
function readOverviewCache() {
  try { return JSON.parse(sessionStorage.getItem(OVERVIEW_KEY) || 'null'); }
  catch { return null; }
}
function saveOverviewCache(o) {
  try { o ? sessionStorage.setItem(OVERVIEW_KEY, JSON.stringify(o)) : sessionStorage.removeItem(OVERVIEW_KEY); }
  catch {  }
}

function esc(v) {
  if (v === null || v === undefined || v === '' || (typeof v === 'number' && Number.isNaN(v)))
    return '<span class="na" title="valeur manquante"></span>';
  return String(v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
const fmt = (v, d = 3) => (typeof v === 'number' ? (Number.isInteger(v) ? String(v) : v.toFixed(d)) : v);
const pct = (v) => (typeof v === 'number' ? (v * 100).toFixed(1) + ' %' : '—');

function toast(msg, type = 'ok') {
  const t = document.createElement('div');
  t.className = `toast ${type}`;
  t.textContent = msg;
  const box = $('#toasts');
  box.appendChild(t);
  while (box.children.length > 3) box.firstElementChild.remove();
  setTimeout(() => t.remove(), 3200);
}

async function run(fn) {
  $('#busy').hidden = false;
  document.body.classList.add('is-busy');
  try { return await fn(); }
  catch (e) { toast(e.message || 'Erreur inattendue', 'error'); console.error(e); }
  finally { $('#busy').hidden = true; document.body.classList.remove('is-busy'); }
}

function renderTable(container, columns, rows) {
  if (!rows.length) { container.innerHTML = '<div class="empty">Rien à afficher.</div>'; return; }
  container.innerHTML = `<table><thead><tr>${columns.map((c) => `<th>${esc(c)}</th>`).join('')}</tr></thead>
    <tbody>${rows.map((r) => `<tr>${r.map((v) => `<td class="${typeof v === 'number' ? 'num' : ''}">${esc(fmt(v))}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

function renderDuplicates(container, d) {
  if (!d || !d.count) { container.innerHTML = '<div class="empty">Aucune ligne en double.</div>'; return; }
  const copy = d.is_copy || [];
  const more = d.involved > d.rows.length ? `<p class="inline-note">${d.rows.length} premières lignes affichées sur ${d.involved}.</p>` : '';
  container.innerHTML = `<table><thead><tr>${d.columns.map((c) => `<th>${esc(c)}</th>`).join('')}</tr></thead>
    <tbody>${d.rows.map((r, i) => `<tr class="${copy[i] ? 'dup-copy' : ''}">${r.map((v) => `<td class="${typeof v === 'number' ? 'num' : ''}">${esc(fmt(v))}</td>`).join('')}</tr>`).join('')}</tbody></table>${more}`;
}

function fillSelect(sel, options, { placeholder = null } = {}) {
  if (!sel) return;
  const prev = sel.multiple ? $$('option:checked', sel).map((o) => o.value) : sel.value;
  sel.innerHTML = (placeholder ? `<option value="">${placeholder}</option>` : '') +
    options.map((o) => { const [v, l] = Array.isArray(o) ? o : [o, o]; return `<option value="${esc(v)}">${esc(l)}</option>`; }).join('');
  if (sel.multiple) $$('option', sel).forEach((o) => (o.selected = prev.includes(o.value)));
  else if (options.some((o) => (Array.isArray(o) ? o[0] : o) === prev)) sel.value = prev;
}

function fillModelSelect(sel) {
  const trained = Object.keys(state.trained).map((k) => [k, MODEL_NAMES[k]]);
  fillSelect(sel, trained, { placeholder: trained.length ? null : 'aucun modèle entraîné' });
}

function showImage(container, src, alt) {
  container.innerHTML = src ? `<img src="${src}" alt="${esc(alt)}">` : '<div class="empty">Le serveur n\'a pas renvoyé d\'image.</div>';
}

function drawChart(id, config) {
  if (charts[id]) charts[id].destroy();
  const canvas = document.getElementById(id);
  if (!window.Chart) { canvas.parentElement.innerHTML = '<div class="empty">Chart.js introuvable dans static/vendor.</div>'; return; }
  Chart.defaults.font.family = 'Inter, sans-serif';
  Chart.defaults.color = COLORS.muted;
  charts[id] = new Chart(canvas, config);
}

function renderFingerprint(o, animate = true) {
  const rows = o.shape[0];
  const missTotal = o.missing.reduce((s, m) => s + m.count, 0), cells = rows * o.shape[1];
  const share = (n, total) => (total ? `${n / total * 100 < 0.1 ? '< 0,1' : (n / total * 100).toFixed(1).replace('.', ',')} %` : '');
  const stat = (v, l, note = '', tip = '') => `<div class="stat${note ? ' alert' : ''}"${tip ? ` title="${esc(tip)}"` : ''}>
    <span class="v">${v}${note ? `<span class="pct">${note}</span>` : ''}</span><span class="l">${l}</span></div>`;
  $('#fp-stats').innerHTML = stat(rows, 'Lignes') + stat(o.shape[1], 'Colonnes')
    + stat(o.duplicates.count, 'Doublons', o.duplicates.count ? share(o.duplicates.count, rows) : '',
      o.duplicates.count ? `${share(o.duplicates.count, rows)} des lignes sont des copies d'une autre ligne` : '')
    + stat(missTotal, 'Valeurs manquantes', missTotal ? share(missTotal, cells) : '',
      missTotal ? `${share(missTotal, cells)} des cellules du jeu sont vides` : '');
  $('#fp-summary').textContent = state.file || 'Aucun fichier importé';

  const box = $('#fp-bars');
  $('#fp-empty')?.remove();
  const existing = new Map($$('.fp-col', box).filter((e) => !e.classList.contains('gone')).map((e) => [e.dataset.col, e]));
  const seen = new Set();

  o.dtypes.forEach((d) => {
    seen.add(d.column);
    let el = existing.get(d.column);
    const fresh = !el;
    if (fresh) {
      el = document.createElement('div');
      el.className = animate ? 'fp-col new' : 'fp-col';
      el.dataset.col = d.column;
      el.innerHTML = '<div class="stack"><div class="blk miss"></div><div class="blk present"></div></div><div class="name"></div>';
    }
    const isNum = o.numeric_columns.includes(d.column);
    const present = rows ? d.non_null / rows : 0, miss = 1 - present;
    el.classList.toggle('num', isNum);
    el.classList.toggle('cat', !isNum);
    el.classList.toggle('target', d.column === state.target);
    const m = $('.blk.miss', el), p = $('.blk.present', el);
    m.style.flexGrow = miss; m.style.minHeight = miss > 0 ? '14px' : '0'; m.style.display = miss > 0 ? '' : 'none';
    p.style.flexGrow = present; p.style.display = present > 0 ? '' : 'none';
    $('.name', el).textContent = d.column;
    el.title = `${d.column} : ${isNum ? 'numérique' : 'catégoriel'}, ${d.non_null} valeurs présentes sur ${rows}, ${d.unique} distinctes`
      + (d.column === state.target ? ' (cible)' : '');
    box.appendChild(el);
    if (fresh && animate) requestAnimationFrame(() => requestAnimationFrame(() => el.classList.remove('new')));
  });

  existing.forEach((el, col) => {
    if (seen.has(col)) return;
    el.classList.add('gone');
    box.appendChild(el);
    setTimeout(() => el.remove(), 500);
  });
  renderSplitCard();
}

function renderSplitCard() {
  if (state.split && state.splitInfo) {
    const { n_train, n_test } = state.splitInfo, t = n_train + n_test;
    $('#fp-split-val').textContent = `${n_train} / ${n_test}`;
    $('#fp-split-sub').textContent = `${n_train} lignes pour le train, ${n_test} pour le test`;
    $('#fp-split-ticks').innerHTML = ticks(40, Math.round((n_train / t) * 40));
  } else {
    $('#fp-split-val').textContent = '—';
    $('#fp-split-sub').textContent = 'Le jeu n\'est pas encore coupé.';
    $('#fp-split-ticks').innerHTML = ticks(40, 0);
  }
}

async function loadOverview() {
  if (!state.loaded) return;
  try {
    const o = await API.overview();
    state.dtypes = o.dtypes;
    saveState();
    saveOverviewCache(o);
    renderFingerprint(o);
    PAGE.onOverview?.(o);
  } catch (e) {
    console.error(e);
    if (API_CONFIG.MOCK || /Aucun dataset/.test(e.message)) {
      resetState();
      $('#fp-bars').innerHTML = '<p class="fp-empty">Le serveur a redémarré : importez de nouveau le fichier.</p>';
      $('#fp-summary').textContent = 'Aucun fichier importé';
      applyDataGate(); updateStatus(); renderSplitCard();
      toast('Le serveur ne connaît plus le dataset : importez de nouveau le fichier.', 'warn');
    }
  }
}

function applyInfo(res) {
  if (res.shape) state.shape = res.shape;
  if (res.columns) state.columns = res.columns;
  if (res.numeric_columns) state.numeric = res.numeric_columns;
  if (res.categorical_columns) state.categorical = res.categorical_columns;
  if (res.post) state.post = res.post;
  if (state.split && res.n_train !== undefined) state.splitInfo = { n_train: res.n_train, n_test: res.n_test };
  saveState();
  PAGE.refresh?.();
  updateStatus();
  loadOverview();
}

function updateStatus() {
  const n = Object.keys(state.trained).length;
  const done = {
    import_data: state.loaded && !!state.target, visualisation: state.loaded, preprocessing: state.split,
    classification: n > 0, evaluation: n > 1, prediction: false,
  };
  $$('.nav-item').forEach((b) => b.classList.toggle('done', !!done[b.dataset.section]));
  $$('.needs-split').forEach((c) => c.classList.toggle('locked', !state.split));
  $$('.before-split').forEach((c) => c.classList.toggle('frozen', state.split));
}

function applyDataGate() {
  const notice = $('#no-data');
  if (!notice) return;
  notice.hidden = state.loaded;
  $('#page-body').hidden = !state.loaded;
}

const cachedOverview = state.loaded ? readOverviewCache() : null;
const currentMode = API_CONFIG.MOCK ? 'demo' : 'real';
$$('#mode-switch button').forEach((b) => {
  b.classList.toggle('active', b.dataset.mode === currentMode);
  b.setAttribute('aria-pressed', b.dataset.mode === currentMode);
  b.addEventListener('click', () => {
    if (b.dataset.mode === currentMode) return;
    if (state.loaded && !confirm('Changer de mode retire le dataset chargé : il faudra le réimporter. Continuer ?')) return;
    try { localStorage.setItem('dm-mode', b.dataset.mode); } catch { }
    try { sessionStorage.removeItem('dm-mock-server'); } catch { }
    resetState();
    location.href = '/import/';
  });
});
applyDataGate();
renderSplitCard();
updateStatus();
if (state.loaded) $('#fp-summary').textContent = state.file;
if (cachedOverview) renderFingerprint(cachedOverview, false);

document.addEventListener('DOMContentLoaded', () => {
  if (state.loaded) PAGE.refresh?.();
  PAGE.init?.();
  if (cachedOverview) PAGE.onOverview?.(cachedOverview);
  loadOverview();
});
