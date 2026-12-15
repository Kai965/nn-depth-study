/*
 * Панель «База данных»: структура базы data/fashion.sqlite (таблицы, связи, число записей)
 * и результаты нескольких SQL-запросов. Снимок базы встраивается при сборке
 * скриптом scripts/export_web.py, поэтому страница работает без сервера.
 */
const esc = v => String(v).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function renderDatabase() {
  const db = MAN.db;
  $('#dbtables').innerHTML = db.tables.map(t => `<tr><td><b>${esc(t.name)}</b>${t.kind === 'view' ? ' <span class="muted">(представление)</span>' : ''}</td>
    <td>${t.columns.map(esc).join(', ')}</td><td>${t.fk.map(esc).join('<br>') || '-'}</td><td class="n">${t.rows.toLocaleString('ru-RU')}</td></tr>`).join('');
  $('#dbqueries').innerHTML = db.queries.map(q => `<div class="q"><code>${esc(q.sql)}</code>
    <table><thead><tr>${q.columns.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead>
    <tbody>${q.rows.map(r => `<tr>${r.map(v => `<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`).join('');
}
