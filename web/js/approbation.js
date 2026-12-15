/*
 * Тестовая апробация:
 *  1) 8 сценариев использования (обычные ответы, трудный класс, неоднозначный случай,
 *     уверенная ошибка, свои фото, пустое изображение, не-картинка);
 *  2) сверка всех 8 моделей с прогнозами Keras на тестовых изображениях.
 */
const SCENARIOS = [
  { title: 'Тест №66, пуловер', i: 66, expect: 'Пуловер' },
  { title: 'Тест №4, рубашка (трудный класс)', i: 4, expect: 'Рубашка' },
  { title: 'Тест №42, платье (неоднозначное)', i: 42, expect: 'На проверку человеку' },
  { title: 'Тест №23, ботинок', i: 23, expect: 'Ботинок' },
  { title: 'Своё фото: ботинок на светлом фоне', sample: 'boot', expect: 'Ботинок' },
  { title: 'Своё фото: брюки', sample: 'trousers', expect: 'Брюки' },
  { title: 'Пустое изображение', sample: 'blank', expect: 'Отказ' },
  { title: 'Текстовый файл вместо картинки', text: true, expect: 'Отказ' },
];

const APPROB = { done: false };   // результаты последней апробации - для выгрузки в Excel

async function runScenarios() {
  const C = MAN.classes, thr = +$('#thr').value, rows = []; let ok = 0;
  APPROB.scenarios = [];
  for (const s of SCENARIOS) {
    let x, err;
    if (s.i != null) x = testImage(s.i);
    else {
      const blob = s.text ? new Blob(['это не картинка'], { type: 'text/plain' }) : await sampleBlob(s.sample);
      ({ x, err } = await readImageFile(blob));
    }
    let got, conf = '-';
    if (err) got = 'Отказ: ' + err.toLowerCase();
    else {
      const p = (await predictAll(x)).cnn6_bn, k = argmax(p); conf = fmt(p[k]);
      got = p[k] >= thr ? C[k] : 'На проверку человеку (похоже на «' + C[k] + '»)';
    }
    const pass = got.startsWith(s.expect); ok += pass;
    APPROB.scenarios.push([s.title, s.expect, got, conf, pass ? 'как ожидалось' : 'ошибка модели']);
    rows.push(`<tr><td>${s.title}</td><td>${s.expect}</td><td>${got}</td><td class="n">${conf}</td><td class="${pass ? 'good' : 'bad2'}">${pass ? 'как ожидалось' : 'ошибка модели'}</td></tr>`);
  }
  $('#scn').innerHTML = rows.join('');
  return ok;
}

async function runApprobation() {
  const n = +$('#nimg').value, L = MAN.check.labels, thr = +$('#thr').value;
  $('#run').disabled = true; $('#xlsx').disabled = true; $('#tres').innerHTML = ''; $('#pstat').textContent = 'Сценарии…';
  Object.assign(APPROB, { done: false, n, thr, date: new Date(), perModel: {} });
  const ok = await runScenarios();
  const order = MAN.models.map(m => m.name), total = order.length * n; let done = 0, agreeAll = 0;
  const t0 = performance.now();
  for (const name of order) {
    await loadModel(name); $('#pstat').textContent = `Считаю ${NAMES[name]}…`;
    const d = await callWorker({ cmd: 'batch', name, n, imgs: IMGS.slice(0, n * 784).buffer }, k => { $('#pbar').style.width = ((done + k) / total * 100) + '%'; });
    done += n; $('#pbar').style.width = (done / total * 100) + '%';
    let acc = 0, agree = 0, accA = 0, nA = 0;
    d.preds.forEach(([k, p], i) => { acc += k === L[i]; agree += k === MAN.check.keras[name][i]; if (p >= thr) { nA++; accA += k === L[i]; } });
    agreeAll += agree;
    APPROB.perModel[name] = { acc: acc / n, agree: agree / n, accepted: nA / n, accAccepted: accA / nA, sec: d.sec, preds: d.preds };
    $('#tres').insertAdjacentHTML('beforeend', `<tr><td>${NAMES[name]}</td><td class="n">${fmt(acc / n)}</td><td class="n">${fmt(agree / n)}</td><td class="n">${fmt(MAN.check.keras_full_acc[name], 2)}</td><td class="n">${d.sec.toFixed(1).replace('.', ',')}</td></tr>`);
    if (name === 'cnn6_bn') {
      $('#kpi').hidden = false; $('#k1').textContent = fmt(acc / n); $('#k3').textContent = fmt(accA / nA);
      $('#k3').nextElementSibling.textContent = `точность cnn6_bn на принятых ответах (принято ${fmt(nA / n, 0)})`;
    }
  }
  $('#k2').textContent = fmt(agreeAll / total);
  $('#pstat').textContent = `Готово: сценарии ${ok} из ${SCENARIOS.length} как ожидалось; ${total} прогнозов сверено с Keras за ${((performance.now() - t0) / 1000).toFixed(0)} с на этом устройстве.`;
  Object.assign(APPROB, { done: true, scenariosOk: ok, agreeAll: agreeAll / total });
  $('#run').disabled = false; $('#xlsx').disabled = false;
}

$('#run').onclick = runApprobation;
$('#xlsx').onclick = downloadExcel;
initPage();
renderDatabase();
