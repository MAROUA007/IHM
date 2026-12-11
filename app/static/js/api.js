const API_CONFIG = {
  MOCK: true,
  BASE_URL: ''
};
try {
  const saved = localStorage.getItem('dm-mode');
  if (saved) API_CONFIG.MOCK = saved === 'demo';
} catch { }

async function request(method, path, body = null, isForm = false) {
  if (API_CONFIG.MOCK) return MockServer.handle(method, path, body);

  const url = API_CONFIG.BASE_URL + path;
  if (method === 'GET') return getJSON(url);
  return isForm ? postForm(url, body) : postJSON(url, body || {});
}

const API = {
  upload(file, opts = {}) {
    const fd = new FormData();
    fd.append('file', file);
    Object.entries(opts).forEach(([k, v]) => fd.append(k, v));
    return request('POST', '/import/upload', fd, true);
  },
  uploadExample: () => {
    const fd = new FormData();
    fd.append('example', '1');
    return request('POST', '/import/upload', fd, true);
  },
  setTarget: (target)          => request('POST', '/import/target', { target }),
  overview:  ()                => request('GET',  '/visualisation/overview'),
  sheets(file) {
    const fd = new FormData();
    fd.append('file', file);
    return request('POST', '/import/sheets', fd, true);
  },
  distribution: (column, bins = '') =>
    request('GET', `/visualisation/distribution?column=${encodeURIComponent(column)}${bins ? `&bins=${bins}` : ''}`),
  box:         (column)        => request('GET',  `/visualisation/box?column=${encodeURIComponent(column)}`),
  correlation: (method)        => request('GET',  `/visualisation/correlation?method=${method}`),
  categories:  (column)        => request('GET',  `/preprocessing/categories?column=${encodeURIComponent(column)}`),
  preprocess:  (step, params = {}) => request('POST', `/preprocessing/${step}`, params),
  numericText: ()              => request('GET',  '/preprocessing/numeric-text'),
  outliersPreview: (factor, columns = []) =>
    request('GET', `/preprocessing/outliers/preview?factor=${factor}&columns=${columns.map(encodeURIComponent).join(',')}`),
  kCurve:      (params)        => request('POST', '/classification/k-curve', params),
  tune:        (model)         => request('POST', '/classification/tune', { model }),
  columnTypes: ()              => request('GET',  '/preprocessing/column-types'),
  train:       (model, params) => request('POST', '/classification/train', { model, params }),
  schema:      ()              => request('GET',  '/prediction/schema'),
  predict:     (model, values) => request('POST', '/prediction/predict', { model, values }),
  crossValidate: (models)      => request('POST', '/evaluation/cross-validate', { models }),
  async downloadCsv() {
    if (API_CONFIG.MOCK) {
      const r = await MockServer.handle('GET', '/preprocessing/download');
      return { blob: new Blob(['\ufeff' + r.csv], { type: 'text/csv' }), filename: r.filename };
    }
    const res = await fetch(API_CONFIG.BASE_URL + '/preprocessing/download');
    if (!res.ok) {
      const e = await res.json().catch(() => ({}));
      throw new Error(e.error || `Erreur ${res.status}`);
    }
    const cd = res.headers.get('Content-Disposition') || '';
    const star = cd.match(/filename\*=UTF-8''([^;]+)/i), plain = cd.match(/filename="?([^";]+)"?/i);
    return { blob: await res.blob(), filename: star ? decodeURIComponent(star[1]) : (plain ? plain[1] : 'dataset.csv') };
  },
};


const MockServer = (() => {
  let seed = 7;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const pick = (a) => a[Math.floor(rand() * a.length)];
  const round = (v, d = 2) => Math.round(v * 10 ** d) / 10 ** d;
  const clone = (o) => JSON.parse(JSON.stringify(o));
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));

  let data = [], original = [], target = null, split = false, trainRatio = 0.8, encoded = false;

  const STORE_KEY = 'dm-mock-server';
  function save() {
    try {
      sessionStorage.setItem(STORE_KEY, JSON.stringify({ data, original, target, split, trainRatio, seed, encoded }));
      return true;
    } catch (e) {
      console.warn('Mode démo : impossible de sauvegarder le dataset dans sessionStorage.', e);
      return false;
    }
  }
  function load() {
    try {
      const s = JSON.parse(sessionStorage.getItem(STORE_KEY) || 'null');
      if (s) ({ data, original, target, split, trainRatio, seed, encoded = false } = s);
    } catch (e) { console.warn('Mode démo : sauvegarde illisible, ignorée.', e); }
  }
  load();

  function generate() {
    seed = 7;
    const villes = ['Alger', 'Alger', 'Oran', 'Constantine', 'Annaba', 'alger', 'Algr', 'oran '];
    const rows = [];
    for (let i = 1; i <= 57; i++) {
      const age = Math.floor(18 + rand() * 52);
      const revenu = Math.round(30000 + rand() * 170000);
      const anciennete = Math.floor(rand() * 20);
      const score = revenu / 200000 + age / 140 + rand() * 0.5;
      rows.push({
        id_client: i,
        age: rand() < 0.06 ? null : age,
        revenu: rand() < 0.05 ? null : revenu,
        revenu_annuel: revenu * 12,
        anciennete,
        ville: rand() < 0.05 ? null : pick(villes),
        sexe: pick(['H', 'F']),
        pays: i === 13 ? 'France' : 'Algérie',
        remarque: rand() < 0.85 ? null : pick(['VIP', 'fidèle']),
        achat: score > 0.95 ? 'oui' : 'non',
      });
    }
    rows[4].age = 150;
    rows[20].revenu = 2500000;
    rows[20].revenu_annuel = 2500000 * 12;
    rows.push(clone(rows[2]), clone(rows[10]), clone(rows[30]));
    return rows;
  }


  const readText = (file, encoding) => new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(r.result);
    r.onerror = () => rej(new Error('Impossible de lire le fichier.'));
    r.readAsText(file, encoding === 'latin-1' ? 'ISO-8859-1' : 'UTF-8');
  });

  function splitLine(line, sep) {
    const out = []; let cur = '', q = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (q) {
        if (ch === '"' && line[i + 1] === '"') { cur += '"'; i++; }
        else if (ch === '"') q = false;
        else cur += ch;
      } else if (ch === '"' && cur.trim() === '') { q = true; cur = ''; }
      else if (ch === sep) { out.push(cur); cur = ''; }
      else cur += ch;
    }
    out.push(cur);
    return out.map((v) => v.trim().replace(/^'(.*)'$/, '$1'));
  }

  function typeColumns(header, rows, naSet, decimal) {
    const numRe = decimal === ','
      ? /^[+-]?(\d+(,\d*)?|,\d+)([eE][+-]?\d+)?$/
      : /^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/;
    const isNa = (v) => v === '' || naSet.has(v.toLowerCase());
    const numeric = header.map((_, j) => rows.every((r) => isNa(r[j] ?? '') || numRe.test(r[j])));
    return rows.map((r) => {
      const o = {};
      header.forEach((h, j) => {
        const v = r[j] ?? '';
        o[h] = isNa(v) ? null : numeric[j] ? parseFloat(decimal === ',' ? v.replace(',', '.') : v) : v;
      });
      return o;
    });
  }

  function uniqueHeader(h) {
    const seen = {};
    return h.map((c, i) => {
      let n = c || `colonne_${i + 1}`;
      if (seen[n] !== undefined) n = `${n}_${++seen[n]}`; else seen[n] = 0;
      return n;
    });
  }

  function parseCsv(text, o) {
    text = text.replace(/^﻿/, '');
    const lines = text.split(/\r?\n/).filter((l) => l.trim() !== '');
    if (!lines.length) throw new Error('Le fichier est vide.');
    let sep = o.sep === '\\t' ? '\t' : o.sep;
    if (!sep || sep === 'auto') {
      const counts = [',', ';', '\t', '|'].map((c) => [c, lines[0].split(c).length - 1]);
      counts.sort((a, b) => b[1] - a[1]);
      sep = counts[0][1] > 0 ? counts[0][0] : ',';
    }
    const cells = lines.map((l) => splitLine(l, sep));
    const width = Math.max(...cells.map((c) => c.length));
    if (width < 2) throw new Error('Une seule colonne lue : vérifiez le séparateur des colonnes.');
    const header = uniqueHeader(o.header === 'false' ? cells[0].map((_, i) => `colonne_${i + 1}`) : cells[0]);
    const body = o.header === 'false' ? cells : cells.slice(1);
    const na = new Set(String(o.na_values || '').split(',').map((v) => v.trim().toLowerCase()).filter(Boolean));
    return typeColumns(header, body, na, o.decimal || '.');
  }

  function parseArff(text) {
    const header = [], rows = [];
    let inData = false;
    text.replace(/^﻿/, '').split(/\r?\n/).forEach((raw) => {
      const line = raw.trim();
      if (!line || line.startsWith('%')) return;
      if (!inData) {
        const m = line.match(/^@attribute\s+('([^']+)'|"([^"]+)"|(\S+))/i);
        if (m) header.push(m[2] || m[3] || m[4]);
        if (/^@data/i.test(line)) inData = true;
      } else if (!line.startsWith('{')) rows.push(splitLine(line, ','));
    });
    if (!header.length) throw new Error('Fichier ARFF sans attributs (@attribute).');
    return typeColumns(uniqueHeader(header), rows, new Set(['?']), '.');
  }

  const cols = () => (data.length ? Object.keys(data[0]) : []);
  const isNull = (v) => v === null || v === undefined || v === '';
  const vals = (c) => data.map((r) => r[c]);
  const nonNull = (c) => vals(c).filter((v) => !isNull(v));
  const isNum = (c) => nonNull(c).every((v) => typeof v === 'number');
  const numCols = () => cols().filter(isNum);
  const catCols = () => cols().filter((c) => !isNum(c));
  const info = (extra = {}) => ({
    shape: [data.length, cols().length], columns: cols(),
    numeric_columns: numCols(), categorical_columns: catCols(), ...extra,
  });

  function quantile(arr, q) {
    const a = [...arr].sort((x, y) => x - y);
    const p = (a.length - 1) * q, b = Math.floor(p);
    return a[b + 1] !== undefined ? a[b] + (p - b) * (a[b + 1] - a[b]) : a[b];
  }
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  function counts(c) {
    const m = {};
    nonNull(c).forEach((v) => (m[v] = (m[v] || 0) + 1));
    return Object.entries(m).map(([value, count]) => ({ value, count })).sort((a, b) => b.count - a.count);
  }
  function corr(x, y) {
    const pairs = data.filter((r) => !isNull(r[x]) && !isNull(r[y]));
    const a = pairs.map((r) => r[x]), b = pairs.map((r) => r[y]);
    const ma = mean(a), mb = mean(b);
    let n = 0, da = 0, db = 0;
    a.forEach((v, i) => { n += (v - ma) * (b[i] - mb); da += (v - ma) ** 2; db += (b[i] - mb) ** 2; });
    return da && db ? round(n / Math.sqrt(da * db), 3) : 0;
  }
  function dupIdx() {
    const seen = new Set(), idx = [];
    data.forEach((r, i) => { const k = JSON.stringify(r); seen.has(k) ? idx.push(i) : seen.add(k); });
    return idx;
  }
  const needData = () => { if (!data.length) throw new Error('Aucun dataset chargé.'); };

  const uri = (svg) => 'data:image/svg+xml;base64,' + btoa(unescape(encodeURIComponent(svg)));
  function boxStats(c, k = 1.5) {
    const v = nonNull(c), q1 = quantile(v, .25), q3 = quantile(v, .75), iqr = q3 - q1;
    return { q1, q3, iqr, low: q1 - k * iqr, high: q3 + k * iqr };
  }
  const cleanNumber = (v) => {
    let t = String(v).replace(/^[\s'"`«»(\[{]+|[\s'"`«»)\]}]+$/g, '').replace(/\s+/g, '').replace(/%$/, '');
    if (/^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$/.test(t)) t = t.replace(/,/g, '');
    else if (/^[+-]?\d+,\d+$/.test(t)) t = t.replace(',', '.');
    return t !== '' && !Number.isNaN(Number(t)) ? Number(t) : null;
  };
  const postInfo = () => ({
    numeric: numCols().filter((c) => c !== target),
    categorical: encoded ? [] : catCols().filter((c) => c !== target),
    missing_train: 0, missing_test: 0, missing_columns: [],
  });
  function svgRoc(auc) {
    const pts = []; for (let i = 0; i <= 20; i++) { const x = i / 20; pts.push([x, Math.pow(x, (1 - auc) / auc)]); }
    const P = (p) => `${50 + p[0] * 300},${330 - p[1] * 300}`;
    return uri(`<svg xmlns="http://www.w3.org/2000/svg" width="380" height="370" font-family="Inter, sans-serif">
      <rect width="100%" height="100%" fill="#fff"/><rect x="50" y="30" width="300" height="300" fill="none" stroke="#ccc"/>
      <line x1="50" y1="330" x2="350" y2="30" stroke="#aaa" stroke-dasharray="4"/>
      <polyline points="${pts.map(P).join(' ')}" fill="none" stroke="#2f6fdf" stroke-width="2.5"/>
      <text x="200" y="20" text-anchor="middle" font-size="13" font-weight="bold">ROC (AUC = ${auc})</text>
      <text x="200" y="360" text-anchor="middle" font-size="11" fill="#7a7a7a">Taux de faux positifs</text>
      <text x="16" y="180" font-size="11" fill="#7a7a7a" transform="rotate(-90 16 180)" text-anchor="middle">Taux de vrais positifs</text></svg>`);
  }
  function svgTree(name) {
    const feats = cols().filter((c) => c !== target), n = numCols().filter((c) => c !== target);
    const a = n[0] || feats[0] || 'x1', b2 = n[1] || feats[1] || 'x2';
    const cl = counts(target).map((c) => c.value), c1 = cl[0] ?? 'A', c2 = cl[1] ?? 'B';
    const med = (c) => (isNum(c) ? `≤ ${round(quantile(nonNull(c), 0.5), 1)}` : '= …');
    const node = (x, y, t, s) => `<rect x="${x - 70}" y="${y}" width="140" height="44" rx="6" fill="#f3f3f3" stroke="#2f6fdf"/>
      <text x="${x}" y="${y + 18}" text-anchor="middle" font-size="12" font-weight="bold">${t}</text><text x="${x}" y="${y + 34}" text-anchor="middle" font-size="10" fill="#7a7a7a">${s}</text>`;
    const l = (x1, y1, x2, y2) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#aab2c5"/>`;
    return uri(`<svg xmlns="http://www.w3.org/2000/svg" width="640" height="300" font-family="Inter, sans-serif"><rect width="100%" height="100%" fill="#fff"/>
      <text x="320" y="20" text-anchor="middle" font-size="13" font-weight="bold">${name}</text>
      ${l(320, 74, 170, 130)}${l(320, 74, 470, 130)}${l(170, 174, 90, 230)}${l(170, 174, 250, 230)}
      ${node(320, 30, `${a} ${med(a)}`, `n=${data.length}`)}${node(170, 130, `${b2} ${med(b2)}`, 'n=…')}${node(470, 130, `${target} = ${c2}`, 'feuille')}
      ${node(90, 230, `${target} = ${c1}`, 'feuille')}${node(250, 230, `${target} = ${c2}`, 'feuille')}</svg>`);
  }

  function confusion(classes, nTest, acc) {
    const per = classes.map(() => Math.max(1, Math.round(nTest / classes.length)));
    const m = classes.map((_, i) => classes.map((_, j) => 0));
    per.forEach((n, i) => {
      const ok = Math.round(n * acc); m[i][i] = ok;
      let rest = n - ok, j = 0;
      while (rest > 0) { if (j % classes.length !== i) { m[i][j % classes.length]++; rest--; } j++; }
    });
    let p = 0, r = 0;
    classes.forEach((_, k) => {
      const col = m.reduce((s, row) => s + row[k], 0), row = m[k].reduce((s, v) => s + v, 0);
      p += col ? m[k][k] / col : 0; r += row ? m[k][k] / row : 0;
    });
    p /= classes.length; r /= classes.length;
    const total = m.flat().reduce((s, v) => s + v, 0), diag = classes.reduce((s, _, k) => s + m[k][k], 0);
    return { matrix: m, accuracy: round(diag / total, 4), precision: round(p, 4), recall: round(r, 4), f1: round((2 * p * r) / (p + r || 1), 4) };
  }

  const routes = {
    'POST /import/sheets': () => ({ sheets: [] }),

    'POST /import/upload': async (b) => {
      let name;
      if (b.get('example')) { data = generate(); name = 'clients_exemple.csv'; }
      else {
        const f = b.get('file'), ext = f.name.split('.').pop().toLowerCase();
        if (ext === 'xlsx' || ext === 'xls')
          throw new Error("Le mode démo ne lit pas Excel. Enregistrez la feuille en CSV, ou branchez le backend Flask.");
        const o = Object.fromEntries([...b.entries()].filter(([k]) => k !== 'file'));
        const text = await readText(f, o.encoding);
        data = ext === 'arff' ? parseArff(text) : parseCsv(text, o);
        if (data.length < 2) throw new Error('Le fichier contient moins de deux lignes de données.');
        name = f.name;
      }
      original = clone(data); target = null; split = false; encoded = false;
      return info({ filename: name, message: 'Fichier importé' });
    },

    'POST /import/target': (b) => {
      needData();
      if (split && b.target !== target) throw new Error(`Le jeu est déjà coupé avec la cible « ${target} ». Cliquez sur « Tout annuler » (Prétraiter) pour en changer.`);
      if (!cols().includes(b.target)) throw new Error('Colonne cible inconnue.');
      const nCls = new Set(nonNull(b.target)).size;
      if (nCls > 50) throw new Error(`« ${b.target} » a ${nCls} valeurs distinctes : c'est une valeur continue, pas une classe. Choisissez une autre cible.`);
      if (nCls < 2) throw new Error(`« ${b.target} » n'a qu'une seule valeur : il n'y a rien à prédire.`);
      target = b.target;
      return info({ target, classes: counts(target).map((c) => c.value), message: `Cible : ${target}` });
    },

    'GET /visualisation/overview': () => {
      needData();
      const c = cols(), dups = dupIdx();
      const groups = {};
      data.forEach((r, i) => (groups[JSON.stringify(r)] ||= []).push(i));
      const involved = Object.values(groups).filter((g) => g.length > 1).flat();
      return info({
        head: { columns: c, rows: data.slice(0, 5).map((r) => c.map((k) => r[k])) },
        dtypes: c.map((k) => ({
          column: k,
          dtype: isNum(k) ? (nonNull(k).every(Number.isInteger) ? 'int64' : 'float64') : 'object',
          non_null: nonNull(k).length, unique: new Set(nonNull(k)).size,
        })),
        duplicates: {
          count: dups.length, involved: involved.length, columns: ['ligne', ...c],
          rows: involved.map((i) => [i + 1, ...c.map((k) => data[i][k])]),
          is_copy: involved.map((i, j) => j > 0 && JSON.stringify(data[i]) === JSON.stringify(data[involved[j - 1]])),
        },
        missing: c.map((k) => {
          const n = data.length - nonNull(k).length;
          return { column: k, count: n, percent: round((n / data.length) * 100, 1) };
        }),
        stats: numCols().map((k) => {
          const v = nonNull(k), m = mean(v);
          return { column: k, min: Math.min(...v), q1: quantile(v, .25), median: quantile(v, .5), q3: quantile(v, .75),
                   max: Math.max(...v), mean: round(m, 3), std: round(Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1 || 1)), 3) };
        }),
      });
    },

    'GET /visualisation/distribution': (_, q) => {
      needData();
      const missing = data.length - nonNull(q.column).length;
      if (isNum(q.column)) {
        const v = nonNull(q.column), mn = Math.min(...v), mx = Math.max(...v);
        const k = +q.bins || Math.max(2, Math.ceil(Math.log2(v.length) + 1)), w = (mx - mn) / k || 1;
        const counts = Array(k).fill(0); v.forEach((x) => counts[Math.min(k - 1, Math.floor((x - mn) / w))]++);
        return { column: q.column, kind: 'numeric', edges: Array.from({ length: k + 1 }, (_, i) => mn + i * w),
                 counts, n: v.length, missing, auto: !q.bins };
      }
      const c = counts(q.column);
      return { column: q.column, kind: 'categorical', labels: c.map((x) => x.value), counts: c.map((x) => x.count),
               n: nonNull(q.column).length, missing, distinct: c.length };
    },

    'GET /visualisation/box': (_, q) => {
      needData();
      if (!isNum(q.column)) throw new Error(`« ${q.column} » n'est pas numérique.`);
      const v = nonNull(q.column), b = boxStats(q.column), inside = v.filter((x) => x >= b.low && x <= b.high);
      const outliers = data.map((r, i) => ({ row: i + 1, value: r[q.column] }))
        .filter((o) => !isNull(o.value) && (o.value < b.low || o.value > b.high)).sort((x, y) => x.value - y.value);
      return { column: q.column, factor: 1.5, n: v.length, min: Math.min(...v), max: Math.max(...v),
               median: quantile(v, .5), ...b, whisker_low: Math.min(...inside), whisker_high: Math.max(...inside), outliers };
    },

    'GET /preprocessing/numeric-text': () => {
      needData();
      const out = [];
      catCols().filter((c) => c !== target).forEach((c) => {
        const raw = nonNull(c), parsed = raw.map(cleanNumber), okN = parsed.filter((v) => v !== null).length;
        if (!raw.length || okN / raw.length < 0.8) return;
        out.push({
          column: c, percent_numeric: round((okN / raw.length) * 100, 1), n_invalid: raw.length - okN,
          invalid_examples: [...new Set(raw.filter((_, i) => parsed[i] === null).map(String))].slice(0, 5),
          examples: raw.map((v, i) => ({ before: String(v), after: parsed[i] }))
            .filter((e) => e.after !== null && e.before !== String(e.after)).slice(0, 5),
        });
      });
      return { columns: out };
    },

    'GET /preprocessing/outliers/preview': (_, q) => {
      needData();
      const k = +q.factor || 1.5, chosen = (q.columns || '').split(',').filter(Boolean);
      const list = (chosen.length ? chosen : numCols().filter((c) => c !== target));
      const nTrain = split ? Math.round(data.length * trainRatio) : data.length, rowsHit = new Set();
      const columns = list.map((c) => {
        const b = boxStats(c, k), hits = [];
        data.forEach((r, i) => { if (!isNull(r[c]) && (r[c] < b.low || r[c] > b.high)) { hits.push(r[c]); rowsHit.add(i); } });
        const inTrain = split ? Math.round(hits.length * trainRatio) : hits.length;
        return { column: c, ...Object.fromEntries(Object.entries(b).map(([a, v]) => [a, round(v, 4)])),
                 n_train: inTrain, percent_train: round((inTrain / nTrain) * 100, 1),
                 n_test: split ? hits.length - inTrain : null, examples: hits.sort((x, y) => x - y).slice(0, 8) };
      });
      return { factor: k, columns, rows_with_outliers: rowsHit.size, percent_rows: round((rowsHit.size / data.length) * 100, 1), split };
    },

    'GET /visualisation/correlation': () => {
      needData();
      const n = numCols();
      return { columns: n, matrix: n.map((a) => n.map((b) => (a === b ? 1 : corr(a, b)))) };
    },

    'GET /preprocessing/categories': (_, q) => ({ column: q.column, values: counts(q.column), missing: data.length - nonNull(q.column).length }),

    'GET /preprocessing/column-types': () => {
      needData();
      const kind = (c) => (isNum(c) ? (nonNull(c).every(Number.isInteger) ? 'int64' : 'float64') : 'object');
      const isDate = (v) => /^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})/.test(String(v));
      const allowed = (c) => {
        const v = nonNull(c), distinct = new Set(v.map((x) => String(x).trim().toLowerCase()));
        const bools = ['1', '0', 'yes', 'no', 'y', 'n', 'true', 'false', 'oui', 'non', 'vrai', 'faux'];
        const now = kind(c) === 'object' ? 'str' : kind(c).startsWith('int') ? 'int' : 'float';
        const ok = {
          int: v.every((x) => Number.isInteger(Number(x))), float: v.every((x) => !Number.isNaN(Number(x))),
          str: true, category: distinct.size <= 50,
          bool: [...distinct].every((x) => bools.includes(x)),
          datetime: !isNum(c) && v.length > 0 && v.every(isDate),
        };
        return ['int', 'float', 'str', 'category', 'bool', 'datetime'].filter((k) => k !== now && ok[k]);
      };
      return { columns: cols().filter((c) => c !== target).map((c) => ({ name: c, dtype: kind(c), allowed: allowed(c) })), locked: split };
    },

    'POST /preprocessing/:step': (b, _, step) => {
      needData();
      if (['missing', 'outliers', 'encoding', 'normalization'].includes(step) && !split)
        throw new Error("Effectuez d'abord la séparation train / test.");

      switch (step) {
        case 'numeric_text': {
          if (split) throw new Error('Le nettoyage se fait avant la coupe train / test. Cliquez sur « Tout annuler » pour le refaire.');
          if (!b.columns?.length) throw new Error('Aucun attribut sélectionné.');
          let lost = 0;
          data.forEach((r) => b.columns.forEach((c) => {
            if (isNull(r[c])) return;
            const v = cleanNumber(r[c]); if (v === null) lost++;
            r[c] = v;
          }));
          return info({ message: `${b.columns.length} colonne(s) converties en nombres${lost ? `, ${lost} valeur(s) devenue(s) manquante(s)` : ''}` });
        }

        case 'types':
          return info({
            message: '42.3 Ko devenus 11.8 Ko',
            details: {
              memory_before_kb: 42.3, memory_after_kb: 11.8,
              changes: cols().map((c) => ({
                column: c,
                before: isNum(c) ? (nonNull(c).every(Number.isInteger) ? 'int64' : 'float64') : 'object',
                after: isNum(c) ? (nonNull(c).every(Number.isInteger) ? 'int32' : 'float32') : 'category',
              })),
            },
          });

        case 'analyze': {
          const s = [];
          cols().forEach((c) => {
            if (c === target) return;
            const miss = ((data.length - nonNull(c).length) / data.length) * 100;
            if (miss > b.empty_threshold) s.push({ column: c, reason: 'Quasi vide', detail: `${round(miss, 1)} % manquants` });
            const top = counts(c)[0];
            if (top && (top.count / data.length) * 100 > b.constant_threshold)
              s.push({ column: c, reason: 'Quasi constant', detail: `« ${top.value} » = ${round((top.count / data.length) * 100, 1)} %` });
          });
          const n = numCols().filter((c) => c !== target);
          n.forEach((a, i) => n.slice(i + 1).forEach((c) => {
            const r = corr(a, c);
            if (Math.abs(r) > b.corr_threshold) s.push({ column: c, reason: 'Forte corrélation', detail: `r = ${r} avec ${a}` });
          }));
          return { suggestions: s, message: `${s.length} attribut(s) suspect(s)` };
        }

        case 'drop_attributes':
          if (!b.columns?.length) throw new Error('Aucun attribut sélectionné.');
          if (b.columns.includes(target)) throw new Error('Impossible de supprimer la colonne cible.');
          data.forEach((r) => b.columns.forEach((c) => delete r[c]));
          return info({ message: `Supprimé(s) : ${b.columns.join(', ')}` });

        case 'duplicates': {
          const idx = new Set(dupIdx()), n = idx.size;
          data = data.filter((_, i) => !idx.has(i));
          return info({ message: `${n} doublon(s) supprimé(s)` });
        }

        case 'standardize': {
          const m = b.mapping || {}, n = Object.keys(m).length;
          if (!n) throw new Error('Aucune correction saisie.');
          data.forEach((r) => { if (!isNull(r[b.column]) && m[r[b.column]] !== undefined) r[b.column] = m[r[b.column]]; });
          return info({ message: `${n} modalité(s) corrigée(s) dans ${b.column}` });
        }

        case 'split': {
          if (!target) throw new Error("Définissez d'abord la colonne cible.");
          split = true; trainRatio = b.train_ratio;
          const nTrain = Math.round(data.length * trainRatio);
          return info({ message: `${nTrain} lignes pour le train, ${data.length - nTrain} pour le test`, n_train: nTrain, n_test: data.length - nTrain, post: postInfo() });
        }

        case 'missing': {
          let filled = 0;
          cols().forEach((c) => {
            const f = isNum(c)
              ? (b.numeric_strategy === 'mean' ? round(mean(nonNull(c))) : quantile(nonNull(c), 0.5))
              : counts(c)[0]?.value;
            data.forEach((r) => { if (isNull(r[c])) { r[c] = f; filled++; } });
          });
          return info({ message: `${filled} valeur(s) imputée(s) (paramètres appris sur le train)`, post: postInfo() });
        }

        case 'outliers': {
          if (b.method === 'none') return info({ message: 'Outliers conservés' });
          let n = 0; const drop = new Set();
          (b.columns?.length ? b.columns : numCols().filter((c) => c !== target)).forEach((c) => {
            const v = nonNull(c), q1 = quantile(v, .25), q3 = quantile(v, .75), i = q3 - q1;
            const lo = q1 - b.factor * i, hi = q3 + b.factor * i;
            data.forEach((r, k) => {
              if (r[c] < lo || r[c] > hi) { n++; b.method === 'clip' ? (r[c] = r[c] < lo ? round(lo) : round(hi)) : drop.add(k); }
            });
          });
          const pctDrop = (drop.size / data.length) * 100, limit = b.max_drop_percent ?? 5;
          if (pctDrop > limit)
            throw new Error(`Supprimer les outliers retirerait ${drop.size} ligne(s), soit ${round(pctDrop, 1)} % du train (limite : ${limit} %). Choisissez « ramener aux bornes », augmentez k ou limitez-vous à certains attributs.`);
          data = data.filter((_, k) => !drop.has(k));
          return info({ message: `${n} outlier(s) ${b.method === 'clip' ? 'remplacé(s) par les bornes' : 'supprimé(s)'}`, post: postInfo() });
        }

        case 'encoding': {
          const e = b.encodings || {};
          if (!Object.keys(e).length) throw new Error('Aucun attribut catégoriel à encoder.');
          encoded = true;
          const lab = Object.keys(e).filter((k) => e[k] === 'label'), oh = Object.keys(e).filter((k) => e[k] === 'onehot');
          return info({ message: [lab.length && `Label : ${lab.join(', ')}`, oh.length && `One-Hot : ${oh.join(', ')}`].filter(Boolean).join('. '), post: postInfo() });
        }

        case 'normalization':
          return info({ message: `${b.method === 'minmax' ? 'Min-Max' : 'Z-score'} appliqué (fit sur train)`, post: postInfo() });

        case 'reset':
          data = clone(original); split = false; encoded = false;
          return info({ message: 'Dataset réinitialisé' });

        case 'convert_types': {
          const types = b.types || {};
          Object.entries(types).forEach(([c, kind]) => {
            data.forEach((r) => {
              if (isNull(r[c])) return;
              if (kind === 'int' || kind === 'float') {
                const v = Number(String(r[c]).replace(/^["']|["']$/g, '').trim());
                if (Number.isNaN(v)) throw new Error(`conversion de '${c}' en ${kind} impossible`);
                r[c] = kind === 'int' ? Math.round(v) : v;
              } else {
                r[c] = String(r[c]);
              }
            });
          });
          return info({ message: `${Object.keys(types).length} colonne(s) convertie(s)` });
        }

        default:
          throw new Error(`Étape inconnue : ${step}`);
      }
    },

    'POST /classification/tune': (b) => {
      if (!split) throw new Error("Effectuez d'abord la séparation train / test.");
      const best = {
        knn: { k: 15, weights: 'uniform', metric: 'euclidean' },
        nb: { variant: 'gaussian', smoothing: 0.1 },
        c45: { max_depth: 5, min_samples_split: 30, min_gain_ratio: 0.005, pruning: false },
        cart: { criterion: 'gini', max_depth: 4, min_samples_split: 2, min_samples_leaf: 10 },
        mlp: { hidden_layers: '32', activation: 'relu', alpha: 0.01, solver: 'adam', learning_rate: 0.01, max_iter: 300, early_stopping: true },
      }[b.model];
      const base = { knn: 0.80, nb: 0.74, c45: 0.90, cart: 0.93, mlp: 0.91 }[b.model];
      const top = Array.from({ length: 5 }, (_, i) => ({ params: best, mean: round(base - i * 0.006, 4), std: round(0.01 + rand() * 0.02, 4) }));
      return { model: b.model, best_params: best, best_score: top[0].mean, best_std: top[0].std, top,
               n_combinations: { knn: 124, nb: 10, c45: 96, cart: 64, mlp: 36 }[b.model], folds: 5,
               grid: 'grille de démonstration', seconds: 0.1 };
    },

    'POST /classification/k-curve': (b) => {
      if (!split) throw new Error("Effectuez d'abord la séparation train / test.");
      const k = [], acc = [];
      for (let i = b.k_min; i <= b.k_max; i++) {
        if (b.odd_only && i % 2 === 0) continue;
        k.push(i); acc.push(round(0.86 - 0.004 * Math.abs(i - 7) + (rand() - 0.5) * 0.03, 4));
      }
      const best = k[acc.indexOf(Math.max(...acc))];
      return { k, accuracy: acc, best_k: best };
    },

    'POST /classification/train': (b) => {
      if (!target) throw new Error("Définissez d'abord la colonne cible.");
      if (!split) throw new Error("Effectuez d'abord la séparation train / test.");
      const classes = counts(target).map((c) => c.value);
      const base = { knn: 0.80, nb: 0.70, c45: 0.88, cart: 0.93, mlp: 0.90 }[b.model];
      const nTest = data.length - Math.round(data.length * trainRatio);
      const cm = confusion(classes, nTest, Math.min(0.98, base + (rand() - 0.5) * 0.06));
      const auc = round(Math.min(0.99, cm.accuracy + 0.05), 3);
      const res = {
        model: b.model, params: b.params, n_train: data.length - nTest, n_test: nTest,
        metrics: { accuracy: cm.accuracy, precision: cm.precision, recall: cm.recall, f1: cm.f1, roc_auc: auc },
        confusion_matrix: { labels: classes, matrix: cm.matrix },
        roc_image: svgRoc(auc),
      };
      if (b.model === 'c45' || b.model === 'cart') res.tree_image = svgTree(b.model === 'c45' ? 'Arbre C4.5' : 'Arbre CART');
      if (b.model === 'mlp') {
        res.loss_curve = Array.from({ length: 60 }, (_, i) => round(0.9 * Math.exp(-i / 14) + 0.08 + (rand() - 0.5) * 0.01, 5));
        res.n_iter = 60; res.converged = true;
      }
      return res;
    },

    'GET /prediction/schema': () => {
      needData();
      return {
        target,
        features: cols().filter((c) => c !== target).map((c) => isNum(c)
          ? { name: c, type: 'numeric', min: Math.min(...nonNull(c)), max: Math.max(...nonNull(c)), mean: round(mean(nonNull(c))) }
          : { name: c, type: 'categorical', options: counts(c).map((x) => x.value) }),
      };
    },

    'POST /evaluation/cross-validate': (b) => {
      if (!split) throw new Error("Effectuez d'abord la séparation train / test.");
      const base = { knn: 0.80, nb: 0.70, c45: 0.88, cart: 0.93, mlp: 0.90 };
      const results = {};
      (b.models || []).forEach((m) => {
        const scores = Array.from({ length: 5 }, () => round(base[m] + (rand() - 0.5) * 0.08, 4));
        const mu = mean(scores), sd = Math.sqrt(mean(scores.map((v) => (v - mu) ** 2)));
        results[m] = { folds: 5, accuracy_mean: mu, accuracy_std: sd, f1_mean: mu - 0.01, f1_std: sd, accuracy_scores: scores };
      });
      if (!Object.keys(results).length) throw new Error("Entraînez au moins un modèle à l'étape Entraîner.");
      return { results };
    },

    'GET /preprocessing/download': () => {
      needData();
      const c = cols();
      const cell = (v) => (isNull(v) ? '' : /[",\n;]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
      const csv = [c.map(cell).join(','), ...data.map((r) => c.map((k) => cell(r[k])).join(','))].join('\n');
      return { csv, filename: 'dataset_pretraite.csv' };
    },

    'POST /prediction/predict': () => {
      const classes = counts(target).map((c) => c.value);
      const raw = classes.map(() => rand() + 0.1), s = raw.reduce((a, v) => a + v, 0);
      const probabilities = {}; classes.forEach((c, i) => (probabilities[c] = round(raw[i] / s, 4)));
      const prediction = classes[raw.indexOf(Math.max(...raw))];
      return { prediction, probabilities };
    },
  };

  const UNDO_KEY = 'dm-mock-undo', STEPS_KEY = 'dm-mock-steps';
  const readJSON = (k, d) => { try { return JSON.parse(sessionStorage.getItem(k) || 'null') ?? d; } catch { return d; } };
  const writeJSON = (k, v) => { try { sessionStorage.setItem(k, JSON.stringify(v)); } catch { /* plein */ } };
  function clearUndo() { writeJSON(UNDO_KEY, []); writeJSON(STEPS_KEY, []); }
  function pushUndo(snap, step) {
    const steps = readJSON(STEPS_KEY, []);
    writeJSON(UNDO_KEY, [...readJSON(UNDO_KEY, []), { ...snap, stepsBefore: steps }].slice(-5));
    writeJSON(STEPS_KEY, [...steps, step]);
  }
  function undoStep() {
    const stack = readJSON(UNDO_KEY, []);
    if (!stack.length) throw new Error('Aucune étape à annuler.');
    const last = stack.pop();
    data = last.data; split = last.split; trainRatio = last.trainRatio; encoded = last.encoded;
    writeJSON(UNDO_KEY, stack); writeJSON(STEPS_KEY, last.stepsBefore);
    const nTrain = Math.round(data.length * trainRatio);
    return info({ message: 'Dernière étape annulée.', can_undo: stack.length > 0, history_steps: last.stepsBefore,
                  split, n_train: split ? nTrain : null, n_test: split ? data.length - nTrain : null });
  }

  return {
    async handle(method, path, body) {
      await wait(250);
      const [p, qs] = path.split('?');
      const q = Object.fromEntries(new URLSearchParams(qs || ''));
      let key = `${method} ${p}`, step = null;
      if (method === 'POST' && p.startsWith('/preprocessing/')) { step = p.split('/').pop(); key = 'POST /preprocessing/:step'; }
      const fn = routes[key];
      if (!fn) throw new Error(`Route mock inconnue : ${key}`);
      let snap = null;
      if (key === 'POST /import/upload') clearUndo();
      if (key === 'POST /preprocessing/:step') {
        if (step === 'undo') { const r = undoStep(); save(); return clone(r); }
        if (step === 'reset') clearUndo();
        else if (step !== 'analyze') snap = { data: clone(data), split, trainRatio, encoded };
      }
      const res = clone(await fn(body, q, step));
      if (snap) { pushUndo(snap, step); res.can_undo = true; }
      if (method !== 'GET' && !save() && key === 'POST /import/upload')
        throw new Error('Fichier trop gros pour le mode démo : il ne tiendrait pas entre deux pages. Branchez le backend Flask (MOCK: false).');
      return res;
    },
  };
})();
