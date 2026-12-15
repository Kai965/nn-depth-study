/*
 * Выгрузка результатов тестовой апробации в Excel (библиотека SheetJS, js/vendor/xlsx.full.min.js).
 * Листы: «Сводка» - метрики всех моделей; «Прогнозы» - ответ каждой модели на каждое изображение;
 * «Ошибки» - ошибки cnn6_bn; «Сценарии» - 8 проверок; «Журнал» - 36 запусков обучения из базы.
 */
function downloadExcel() {
  if (!APPROB.done) return;
  const C = MAN.classes, L = MAN.check.labels, n = APPROB.n, names = MAN.models.map(m => m.name);
  const r1 = v => Math.round(v * 1000) / 10;   // доля -> проценты с одним знаком

  const summary = [['Модель', 'Описание', 'Параметров', 'Точность в браузере, %', 'Совпадение с Keras, %',
    'Принято при пороге, %', 'Точность принятых, %', 'Keras, весь тест (сид 0), %', 'Val, среднее по сидам, %', 'Время, с']];
  for (const name of names) {
    const r = APPROB.perModel[name], info = MAN.model_info[name];
    summary.push([name, info.description, info.params, r1(r.acc), r1(r.agree), r1(r.accepted), r1(r.accAccepted),
      r1(MAN.check.keras_full_acc[name]), r1(info.val_acc), Math.round(r.sec * 10) / 10]);
  }
  summary.push([], ['Дата апробации', APPROB.date.toLocaleString('ru-RU')], ['Изображений', n], ['Порог отказа', APPROB.thr],
    ['Сценарии как ожидалось', `${APPROB.scenariosOk} из ${APPROB.scenarios.length}`], ['Совпадение с Keras, все модели, %', r1(APPROB.agreeAll)]);

  const preds = [['№ изображения', 'Истинный класс', 'cnn6_bn: прогноз', 'cnn6_bn: уверенность', 'Решение', 'Верно',
    ...names.filter(m => m !== 'cnn6_bn').map(m => m + ': прогноз')]];
  const errors = [['№ изображения', 'Истинный класс', 'Прогноз cnn6_bn', 'Уверенность', 'Решение']];
  const best = APPROB.perModel.cnn6_bn.preds;
  for (let i = 0; i < n; i++) {
    const [k, p] = best[i], decision = p >= APPROB.thr ? 'принят' : 'на проверку человеку';
    preds.push([i, C[L[i]], C[k], Math.round(p * 1000) / 1000, decision, k === L[i] ? 'да' : 'нет',
      ...names.filter(m => m !== 'cnn6_bn').map(m => C[APPROB.perModel[m].preds[i][0]])]);
    if (k !== L[i]) errors.push([i, C[L[i]], C[k], Math.round(p * 1000) / 1000, decision]);
  }
  const scen = [['Вход', 'Ожидалось', 'Получено (cnn6_bn)', 'Уверенность', 'Итог'], ...APPROB.scenarios];
  const runs = [['ID запуска', 'Модель', 'Сид', 'Эпох', 'Лучшая эпоха', 'Train acc', 'Val acc', 'Val loss', 'Разрыв', 'Время, с', 'Коммит'], ...MAN.runs];

  const wb = XLSX.utils.book_new();
  const add = (rows, title, widths) => {
    const ws = XLSX.utils.aoa_to_sheet(rows);
    ws['!cols'] = widths.map(w => ({ wch: w }));
    XLSX.utils.book_append_sheet(wb, ws, title);
  };
  add(summary, 'Сводка', [16, 46, 11, 14, 14, 13, 13, 16, 14, 9]);
  add(preds, 'Прогнозы', [8, 14, 16, 12, 20, 7, 14, 14, 14, 14, 14, 14, 14]);
  add(errors, 'Ошибки', [8, 14, 16, 12, 20]);
  add(scen, 'Сценарии', [36, 22, 44, 12, 16]);
  add(runs, 'Журнал', [16, 14, 6, 6, 8, 9, 9, 9, 9, 9, 10]);
  XLSX.writeFile(wb, 'NN_approbation_report.xlsx');
}
