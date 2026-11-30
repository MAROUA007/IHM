$('#btn-load-form').addEventListener('click', () => run(async () => {
  if (!$('#pred-model').value) throw new Error('Entraînez d\'abord un modèle, à l\'étape 4.');
  const s = await API.schema();
  $('#pred-form').innerHTML = s.features.map((f) => f.type === 'numeric'
    ? `<label>${esc(f.name)}<input type="number" step="any" name="${esc(f.name)}" data-type="numeric"
         placeholder="entre ${fmt(f.min, 2)} et ${fmt(f.max, 2)}"></label>`
    : `<label>${esc(f.name)}<select name="${esc(f.name)}" data-type="categorical">
         ${f.options.map((o) => `<option value="${esc(o)}">${esc(o)}</option>`).join('')}</select></label>`).join('');
  $('#pred-actions').hidden = false;
  $('#pred-result').hidden = true;
}));

$('#btn-predict').addEventListener('click', () => run(async () => {
  const values = {}, missing = [];
  $$('#pred-form [name]').forEach((el) => {
    if (el.dataset.type === 'numeric') {
      if (el.value === '') missing.push(el.name);
      values[el.name] = el.value === '' ? null : parseFloat(el.value);
    } else values[el.name] = el.value;
  });
  if (missing.length) throw new Error(`Remplissez aussi : ${missing.join(', ')}.`);

  const r = await API.predict($('#pred-model').value, values);
  $('#pred-class').textContent = r.prediction;
  $('#pred-probas').innerHTML = r.probabilities
    ? Object.entries(r.probabilities).sort((a, b) => b[1] - a[1]).map(([c, p]) => `<div class="proba-row">
        <div class="proba-top"><span>${esc(c)}</span><b>${(p * 100).toFixed(1)} %</b></div>
        <div class="ticks">${ticks(40, Math.round(p * 40))}</div></div>`).join('')
    : '';
  $('#pred-result').hidden = false;
}));

PAGE.init = () => fillModelSelect($('#pred-model'));
