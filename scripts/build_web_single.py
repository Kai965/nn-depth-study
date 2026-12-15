"""Собирает автономный файл web/dist/NN_demo.html: страница, модели и тестовые изображения в одном файле.
Его можно открыть двойным щелчком без сервера и интернета (данные встроены в base64)."""
import base64, json
from pathlib import Path
W = Path(__file__).resolve().parents[1] / "web"
man = json.loads((W / "manifest.json").read_text())
bins = {f"models/{m['name']}.bin": (W / "models" / f"{m['name']}.b64.txt").read_text().strip() for m in man["models"]}
bins["check_images.bin"] = (W / "check_images.b64.txt").read_text().strip()
for p in (W / "samples").glob("*.png"):
    bins[f"samples/{p.name}"] = base64.b64encode(p.read_bytes()).decode()
emb = json.dumps({"manifest": man, "bins": bins}, ensure_ascii=False)
html = (W / "index.html").read_text().replace("<script type=\"text/plain\" id=\"wsrc\">",
        f"<script type=\"application/json\" id=\"emb\">{emb}</script>\n<script type=\"text/plain\" id=\"wsrc\">", 1)
(W / "dist").mkdir(exist_ok=True)
(W / "dist" / "NN_demo.html").write_text(html)
print("web/dist/NN_demo.html", round(len(html) / 1e6, 1), "MB")
