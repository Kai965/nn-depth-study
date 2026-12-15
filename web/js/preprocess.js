/*
 * Подготовка собственного изображения - те же правила, что в src/inference.py:
 *  1) оттенки серого; 2) дополнение до квадрата цветом фона и масштаб 28x28;
 *  3) светлый фон -> инверсия (в Fashion-MNIST предмет светлый на чёрном);
 *  4) пустое или однотонное изображение (разброс яркости < 0,02) -> отказ.
 */
const MIN_STD = 0.02;

function preprocessImage(src) {
  const w = src.width, h = src.height, n = Math.max(w, h);
  const t = document.createElement('canvas'); t.width = t.height = n;
  const g = t.getContext('2d');
  g.drawImage(src, 0, 0);
  const d0 = g.getImageData(0, 0, n, n).data, lum = i => .299 * d0[i] + .587 * d0[i + 1] + .114 * d0[i + 2];
  let s = 0, c = 0;                                       // средняя яркость рамки = цвет фона
  for (let x = 0; x < w; x++) { s += lum(x * 4) + lum(((h - 1) * n + x) * 4); c += 2; }
  for (let y = 0; y < h; y++) { s += lum(y * n * 4) + lum((y * n + w - 1) * 4); c += 2; }
  const bg = Math.round(s / c);
  g.fillStyle = `rgb(${bg},${bg},${bg})`; g.fillRect(0, 0, n, n);
  g.drawImage(src, Math.floor((n - w) / 2), Math.floor((n - h) / 2));

  const o = document.createElement('canvas'); o.width = o.height = 28;
  const go = o.getContext('2d'); go.imageSmoothingEnabled = true; go.imageSmoothingQuality = 'high';
  go.drawImage(t, 0, 0, 28, 28);
  const d = go.getImageData(0, 0, 28, 28).data, x = new Float32Array(784);
  for (let i = 0; i < 784; i++) x[i] = (.299 * d[i * 4] + .587 * d[i * 4 + 1] + .114 * d[i * 4 + 2]) / 255;

  let border = 0;
  for (let i = 0; i < 28; i++) border += x[i] + x[27 * 28 + i] + x[i * 28] + x[i * 28 + 27];
  if (border / 112 > .5) for (let i = 0; i < 784; i++) x[i] = 1 - x[i];

  let mu = 0; for (const v of x) mu += v; mu /= 784;
  let sd = 0; for (const v of x) sd += (v - mu) ** 2;
  return { x, sd: Math.sqrt(sd / 784) };
}

/** Файл -> {x} или {err}. Неизображение и пустая картинка отклоняются, как в Python-версии (код 3). */
async function readImageFile(blob) {
  let bmp;
  try { bmp = await createImageBitmap(blob); } catch (e) { return { err: 'Файл не является изображением' }; }
  const { x, sd } = preprocessImage(bmp);
  if (sd < MIN_STD) return { x, err: 'Изображение пустое или однотонное: объект не найден' };
  return { x };
}
