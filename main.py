"""Точка входа проекта «Влияние архитектуры нейронной сети» (кейс 19).

Запуск (кнопка ▶ в VS Code или команда в терминале):
    python main.py              - открыть сайт проекта: веб-версию прототипа (web/index.html)
    python main.py streamlit    - запустить Streamlit-версию на http://localhost:8501
    python main.py cli          - классифицировать пример data/samples/boot.png из командной строки
    python main.py tests        - запустить 25 автотестов (pytest)

Веб-версия работает без установки: нейросеть (web/js/nn.js) считает прямо в браузере,
веса моделей лежат в web/data/, результаты эксперимента - в базе data/fashion.sqlite.
"""
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def open_site():
    page = ROOT / "web" / "index.html"
    print(f"Открываю сайт проекта: {page}")
    webbrowser.open(page.as_uri())


def run(*args):
    return subprocess.call([sys.executable, *args], cwd=ROOT)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "site"
    if mode == "site":
        open_site()
    elif mode == "streamlit":
        sys.exit(run("-m", "streamlit", "run", "app/streamlit_app.py"))
    elif mode == "cli":
        sys.exit(run("-m", "src.cli", "data/samples/boot.png", "--model", "cnn6_bn", "--threshold", "0.6"))
    elif mode == "tests":
        sys.exit(run("-m", "pytest", "-v"))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
