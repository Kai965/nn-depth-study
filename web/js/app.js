/*
 * Интерфейс страницы «Проверка изображения» и «Как устроена работа».
 * Данные (модели, тестовые изображения, примеры) подключаются файлами из папки data/
 * и лежат в глобальном объекте NN_DATA.
 */
const $ = s => document.querySelector(s);
const fmt = (v, d = 1) => (v * 100).toFixed(d).replace('.', ',') + ' %';
const b64ToBuffer = s => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u.buffer; };

const MAN = NN_DATA.manifest;                                   // классы, архитектуры, прогнозы Keras
const IMGS = new Uint8Array(b64ToBuffer(NN_DATA.testImages));   // первые 1000 тестовых изображений
const NAMES = { softmax: 'softmax (база)', mlp1: 'MLP, 1 слой', mlp3: 'MLP, 3 слоя', mlp8: 'MLP, 8 слоёв',
  mlp8_sigmoid: 'MLP, 8 слоёв, сигмоида', mlp8_bn_do: 'MLP, 8 + BN + Dropout', cnn2: 'CNN, 2 блока', cnn6_bn: 'CNN, 6 слоёв + BN' };
const VAL_ACC = { softmax: .8588, mlp1: .8873, mlp3: .8852, mlp8: .8822, mlp8_sigmoid: .8722, mlp8_bn_do: .8750, cnn2: .9061, cnn6_bn: .9251 };

/* ---------- связь с фоновым потоком ---------- */
const worker = createNNWorker();
let seq = 0; const waiting = {};
worker.onmessage = e => { const f = waiting[e.data.id]; if (f) f(e.data); };
function callWorker(msg, onProgress) {
  return new Promise(res => {
    const id = ++seq;
    waiting[id] = d => { if (d.prog) { onProgress && onProgress(d.prog); return; } delete waiting[id]; res(d); };
    worker.postMessage({ ...msg, id }, msg.buf ? [msg.buf] : []);
  });
}
const loaded = {};
function loadModel(name) {
  if (!loaded[name]) {
    const model = MAN.models.find(m => m.name === name);
    loaded[name] = callWorker({ cmd: 'load', model, buf: b64ToBuffer(NN_DATA.models[name]) });
  }
  return loaded[name];
}
async function predictAll(x) {
  const names = MAN.models.map(m => m.name);
  await Promise.all(names.map(loadModel));
  return (await callWorker({ cmd: 'predict', names, x: Array.from(x) })).r;
}

/* ---------- рисование ---------- */
function drawImage(cv, x) {
  const g = cv.getContext('2d'), im = g.createImageData(28, 28);
  for (let i = 0; i < 784; i++) { const v = Math.round(x[i] * 255); im.data.set([v, v, v, 255], i * 4); }
  g.putImageData(im, 0, 0);
}
const testImage = i => { const x = new Float32Array(784); for (let j = 0; j < 784; j++) x[j] = IMGS[i * 784 + j] / 255; return x; };

/* ---------- ответ модели ---------- */
let trueClass = null, lastResult = null;
async function showImage(x, truth) {
  trueClass = truth; drawImage($('#big'), x);
  $('#verdict').textContent = 'Считаю…';
  render(await predictAll(x));
}
function render(r) {
  if (!r) return; lastResult = r;
  const sel = $('#model').value, thr = +$('#thr').value, p = r[sel], C = MAN.classes;
  const order = [...p.keys()].sort((a, b) => p[b] - p[a]), best = order[0];
  $('#verdict').innerHTML = p[best] >= thr
    ? `<span class="ok">${C[best]}</span><small>Уверенность ${fmt(p[best])} - не ниже порога, ответ принят</small>`
    : `<span class="warn">На проверку человеку</span><small>Похоже на «${C[best]}», но уверенность ${fmt(p[best])} ниже порога ${thr.toFixed(2).replace('.', ',')}</small>`;
  $('#bars').innerHTML = order.map((i, j) => `<div class="bar ${j === 0 ? 'top' : ''}"><span>${C[i]}</span><i><b style="width:${(p[i] * 100).toFixed(1)}%"></b></i><span>${fmt(p[i])}</span></div>`).join('');
  $('#cmp').innerHTML = MAN.models.map(m => {
    const q = r[m.name], k = argmax(q), cls = trueClass == null ? '' : (k === trueClass ? ' class="ok"' : ' class="warn"');
    return `<tr${m.name === sel ? ' style="font-weight:600"' : ''}><td>${NAMES[m.name]}</td><td${cls}>${q[k] < thr ? '? ' : ''}${C[k]}</td><td class="n">${fmt(q[k])}</td></tr>`;
  }).join('');
  $('#truth').textContent = trueClass == null
    ? 'Своё изображение: правильный ответ неизвестен. «?» - уверенность ниже порога.'
    : `Правильный ответ (разметка датасета): ${C[trueClass]}. Зелёным - верные ответы, оранжевым - ошибки, «?» - уверенность ниже порога.`;
}
function showReject(msg, x) {
  lastResult = null;
  if (x) drawImage($('#big'), x); else $('#big').getContext('2d').clearRect(0, 0, 28, 28);
  $('#verdict').innerHTML = `<span class="warn">Отказ</span><small>${msg}. Так же отвечает Python-версия (код выхода 3).</small>`;
  $('#bars').innerHTML = ''; $('#cmp').innerHTML = ''; $('#truth').textContent = '';
}

/* ---------- свои файлы и примеры ---------- */
const unpress = () => document.querySelectorAll('.gal button').forEach(b => b.setAttribute('aria-pressed', 'false'));
async function openUserFile(blob) { unpress(); const r = await readImageFile(blob); if (r.err) return showReject(r.err, r.x); showImage(r.x, null); }
const sampleBlob = name => fetch(NN_DATA.samples[name]).then(r => r.blob());   // data:-адрес, работает без сервера

/* ---------- запуск ---------- */
function initPage() {
  $('#acc').innerHTML = Object.entries(VAL_ACC).map(([k, v]) =>
    `<div class="${k.startsWith('cnn') ? 'cnn' : ''} ${k === 'cnn6_bn' ? 'best' : ''}"><span>${NAMES[k]}</span><i><b style="width:${((v - .8) / .15 * 100).toFixed(1)}%"></b></i><span>${fmt(v)}</span></div>`).join('');
  $('#model').innerHTML = MAN.models.map(m => `<option value="${m.name}" ${m.name === 'cnn6_bn' ? 'selected' : ''}>${NAMES[m.name]}</option>`).join('');
  $('#model').onchange = () => render(lastResult);
  $('#thr').oninput = () => { $('#thrv').textContent = (+$('#thr').value).toFixed(2).replace('.', ','); render(lastResult); };

  // галерея: №66, по 2 верных примера на класс и 5 ошибок лучшей модели
  const L = MAN.check.labels, K = MAN.check.keras.cnn6_bn, pick = [66];
  for (let c = 0; c < 10; c++) { let n = 0; for (let i = 0; i < L.length && n < 2; i++) if (L[i] === c && K[i] === c && !pick.includes(i)) { pick.push(i); n++; } }
  let e = 0; for (let i = 0; i < L.length && e < 5; i++) if (K[i] !== L[i] && !pick.includes(i)) { pick.push(i); e++; }
  $('#gal').innerHTML = pick.map(i => `<button type="button" data-i="${i}" aria-pressed="false" title="Тест №${i}: ${MAN.classes[L[i]]}"><canvas class="px" width="28" height="28"></canvas><span class="tag ${K[i] !== L[i] ? 'bad' : ''}">${MAN.classes[L[i]]}</span></button>`).join('');
  document.querySelectorAll('.gal button').forEach(b => {
    const i = +b.dataset.i; drawImage(b.querySelector('canvas'), testImage(i));
    b.onclick = () => { unpress(); b.setAttribute('aria-pressed', 'true'); showImage(testImage(i), L[i]); };
  });

  $('#pick').onclick = () => $('#file').click();
  $('#file').onchange = e => { const f = e.target.files[0]; if (f) openUserFile(f); };
  const dz = $('#drop');
  dz.ondragover = e => { e.preventDefault(); dz.classList.add('over'); };
  dz.ondragleave = () => dz.classList.remove('over');
  dz.ondrop = e => { e.preventDefault(); dz.classList.remove('over'); const f = e.dataTransfer.files[0]; if (f) openUserFile(f); };
  document.querySelectorAll('[data-s]').forEach(b => b.onclick = () => sampleBlob(b.dataset.s).then(openUserFile));

  document.querySelector('.gal button[data-i="66"]').click();
}
