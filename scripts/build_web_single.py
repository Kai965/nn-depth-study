"""Собирает автономный файл web/dist/NN_demo.html: страница, стили, скрипты и данные в одном файле.
Удобно отправить одним файлом; для работы в VS Code используется сам web/index.html."""
import re
from pathlib import Path

W = Path(__file__).resolve().parents[1] / "web"
html = (W / "index.html").read_text()
html = html.replace('<link rel="stylesheet" href="css/style.css">', "<style>\n" + (W / "css/style.css").read_text() + "</style>")
html = re.sub(r'<script src="([^"]+)"></script>', lambda m: "<script>\n" + (W / m.group(1)).read_text() + "</script>", html)
(W / "dist").mkdir(exist_ok=True)
(W / "dist" / "NN_demo.html").write_text(html)
print("web/dist/NN_demo.html", round(len(html) / 1e6, 1), "MB")
