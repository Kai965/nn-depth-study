"""Сверка выгрузки веб-версии (NN_approbation_report.xlsx) с базой SQLite.

Использование: python scripts/check_excel.py путь/к/NN_approbation_report.xlsx
Проверяет, что на листе «Прогнозы» истинные классы и прогнозы cnn6_bn совпадают с таблицами
images и predictions, а лист «Ошибки» содержит ровно те изображения, что и представление errors.
Протокол сохраняется в experiments/results/excel_check.txt.
"""
import sys
from pathlib import Path

import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import CLASS_NAMES_RU, ROOT  # noqa: E402
from src.database import connect  # noqa: E402


def main(path):
    wb = openpyxl.load_workbook(path, read_only=True)
    rows = list(wb["Прогнозы"].iter_rows(min_row=2, values_only=True))
    n = len(rows)
    con = connect()
    db = {i: (lab, pred) for i, lab, pred in con.execute(
        "SELECT i.id, i.label, p.pred FROM images i JOIN predictions p ON p.image_id = i.id "
        "WHERE p.model = 'cnn6_bn' AND i.id < ?", (n,))}
    same_label = sum(CLASS_NAMES_RU[db[r[0]][0]] == r[1] for r in rows)
    same_pred = sum(CLASS_NAMES_RU[db[r[0]][1]] == r[2] for r in rows)
    xl_err = {r[0] for r in wb["Ошибки"].iter_rows(min_row=2, values_only=True)}
    db_err = {r[0] for r in con.execute("SELECT image_id FROM errors WHERE model = 'cnn6_bn' AND image_id < ?", (n,))}
    lines = [f"Файл: {Path(path).name}",
             f"Строк на листе «Прогнозы»: {n}",
             f"Истинный класс совпал с таблицей images: {same_label} из {n}",
             f"Прогноз cnn6_bn совпал с таблицей predictions: {same_pred} из {n}",
             f"Лист «Ошибки»: {len(xl_err)} строк; представление errors: {len(db_err)}; совпадают: {xl_err == db_err}",
             f"Листы книги: {', '.join(wb.sheetnames)}"]
    out = ROOT / "experiments" / "results" / "excel_check.txt"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return same_label == n and same_pred == n and xl_err == db_err


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
