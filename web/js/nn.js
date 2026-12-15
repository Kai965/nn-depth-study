/*
 * Прямой проход нейронной сети (инференс) на чистом JavaScript.
 *
 * Веса выгружены из Keras скриптом scripts/export_web.py. Слои BatchNormalization
 * уже свёрнуты в веса предыдущего Conv2D/Dense, Dropout на прогнозе не нужен,
 * поэтому сеть описывается списком операций: conv, pool, dense (+ функция активации).
 * Порядок осей как в Keras: высота x ширина x каналы (HWC).
 */

/** Свёртка 3x3 (padding "same" или "valid"), ядро в формате [ky][kx][cin][cout]. */
function conv2d(a, h, c, op, W) {
  const k = op.k, ci = op.cin, co = op.cout, p = op.pad === 'same' ? 1 : 0, H = p ? h : h - 2;
  const out = new Float32Array(H * H * co);
  for (let y = 0; y < H; y++) for (let x = 0; x < H; x++) {
    const o = (y * H + x) * co;
    for (let q = 0; q < co; q++) out[o + q] = W[op.b + q];
    for (let ky = 0; ky < k; ky++) {
      const iy = y + ky - p; if (iy < 0 || iy >= h) continue;
      for (let kx = 0; kx < k; kx++) {
        const ix = x + kx - p; if (ix < 0 || ix >= h) continue;
        const ib = (iy * h + ix) * c, wb = op.w + (ky * k + kx) * ci * co;
        for (let i = 0; i < ci; i++) {
          const v = a[ib + i]; if (v === 0) continue;
          const wr = wb + i * co;
          for (let q = 0; q < co; q++) out[o + q] += v * W[wr + q];
        }
      }
    }
  }
  return { a: out, h: H, c: co };
}

/** Подвыборка MaxPooling 2x2 с шагом 2. */
function maxPool2(a, h, c) {
  const H = h >> 1, out = new Float32Array(H * H * c);
  for (let y = 0; y < H; y++) for (let x = 0; x < H; x++) for (let q = 0; q < c; q++) {
    let m = -Infinity;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
      const v = a[((2 * y + dy) * h + 2 * x + dx) * c + q]; if (v > m) m = v;
    }
    out[(y * H + x) * c + q] = m;
  }
  return { a: out, h: H, c };
}

/** Полносвязный слой: out = a·W + b, матрица W в формате [in][out]. */
function dense(a, op, W) {
  const n = op.in, m = op.out, out = new Float32Array(m);
  for (let q = 0; q < m; q++) out[q] = W[op.b + q];
  for (let i = 0; i < n; i++) {
    const v = a[i]; if (v === 0) continue;
    const r = op.w + i * m;
    for (let q = 0; q < m; q++) out[q] += v * W[r + q];
  }
  return out;
}

/** Функции активации: relu, sigmoid, softmax (на месте). */
function activate(a, act) {
  if (act === 'relu') { for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; }
  else if (act === 'sigmoid') { for (let i = 0; i < a.length; i++) a[i] = 1 / (1 + Math.exp(-a[i])); }
  else if (act === 'softmax') {
    let mx = -Infinity; for (const v of a) if (v > mx) mx = v;
    let s = 0; for (let i = 0; i < a.length; i++) { a[i] = Math.exp(a[i] - mx); s += a[i]; }
    for (let i = 0; i < a.length; i++) a[i] /= s;
  }
  return a;
}

/** Прогноз одной модели: x - изображение 28x28 (784 числа 0..1), результат - 10 вероятностей. */
function nnForward(model, W, x) {
  let a = x, h = 28, c = 1;
  for (const op of model.ops) {
    if (op.t === 'conv') ({ a, h, c } = conv2d(a, h, c, op, W));
    else if (op.t === 'pool') ({ a, h, c } = maxPool2(a, h, c));
    else a = dense(a, op, W);
    activate(a, op.act);
  }
  return a;
}

/** Номер класса с наибольшей вероятностью. */
function argmax(p) { let k = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[k]) k = i; return k; }

/*
 * Фоновый поток (Web Worker): тяжёлые вычисления не блокируют страницу.
 * Код потока собирается из функций выше, поэтому работает и при открытии файла двойным щелчком.
 */
function workerMain() {
  const M = {};
  onmessage = e => {
    const d = e.data;
    if (d.cmd === 'load') { M[d.model.name] = { model: d.model, W: new Float32Array(d.buf) }; postMessage({ id: d.id }); }
    else if (d.cmd === 'predict') {
      const r = {};
      for (const n of d.names) r[n] = Array.from(nnForward(M[n].model, M[n].W, d.x));
      postMessage({ id: d.id, r });
    } else if (d.cmd === 'batch') {   // прогон по тестовой выборке для апробации
      const m = M[d.name], imgs = new Uint8Array(d.imgs), preds = [], t = performance.now(), x = new Float32Array(784);
      for (let j = 0; j < d.n; j++) {
        for (let i = 0; i < 784; i++) x[i] = imgs[j * 784 + i] / 255;
        const p = nnForward(m.model, m.W, x), k = argmax(p);
        preds.push([k, p[k]]);
        if (j % 25 === 24) postMessage({ id: d.id, prog: j + 1 });
      }
      postMessage({ id: d.id, done: true, preds, sec: (performance.now() - t) / 1000 });
    }
  };
}

function createNNWorker() {
  const src = [conv2d, maxPool2, dense, activate, nnForward, argmax].map(f => f.toString()).join('\n')
    + '\n(' + workerMain.toString() + ')();';
  return new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })));
}
