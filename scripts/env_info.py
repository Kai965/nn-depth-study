"""Фиксирует версии среды в experiments/results/environment.json."""
import json, os, platform, sys
from pathlib import Path
import numpy, pandas, scipy, sklearn, streamlit, pytest, tensorflow as tf
ROOT = Path(__file__).resolve().parents[1]
cpu = "CPU"
try:
    for l in open("/proc/cpuinfo"):
        if l.startswith("model name"):
            cpu = l.split(":", 1)[1].strip(); break
except OSError:
    pass
env = {"hardware": f"{cpu}, {os.cpu_count()} ядра, без GPU",
       "python": platform.python_version(), "tf": f"TensorFlow {tf.__version__}, Keras {tf.keras.__version__}",
       "tf_short": tf.__version__,
       "libs": f"{numpy.__version__} / {scipy.__version__} / {sklearn.__version__} / {pandas.__version__}",
       "libs2": f"{streamlit.__version__} / {pytest.__version__}"}
(ROOT / "experiments" / "results").mkdir(parents=True, exist_ok=True)
json.dump(env, open(ROOT / "experiments" / "results" / "environment.json", "w"), ensure_ascii=False, indent=1)
print(env)
