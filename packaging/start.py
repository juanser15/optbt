"""Run the options backtester on this computer: python start.py   (Python 3.11 or newer; the first run installs what it needs)"""
import os
import shutil
import subprocess
import sys
import threading
import time
import venv
import webbrowser
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = os.environ.get("PORT", "8765")
if sys.version_info < (3, 11):
    sys.exit("Python 3.11 or newer is needed; this is " + sys.version.split()[0])
env = HERE / ".venv"
py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if not (env / "ok").exists():
    print("First run: installing the libraries (a few minutes, only once)...")
    venv.create(env, with_pip=True)
    subprocess.check_call([str(py), "-m", "pip", "install", "-q", "numpy", "pandas>=2.2,<3", "pyarrow", "zstandard", "duckdb", "numba", "scipy", "fastapi", "uvicorn", "pyyaml", "matplotlib"])
    (env / "ok").write_text("ok")
url = f"http://127.0.0.1:{PORT}/#intraday"
if "--no-browser" not in sys.argv:
    threading.Thread(target=lambda: (time.sleep(6), webbrowser.open(url)), daemon=True).start()
print("Open", url, " (Ctrl+C to stop)")
d = HERE / "data"
for z in sorted(HERE.glob("optbt-etf-minutes*")):          # extra data dropped next to this file: a zip, or the folder it unzips to
    print("Adding", z.name, "...")
    if z.suffix == ".zip":
        with zipfile.ZipFile(z) as f:
            for m in f.namelist():
                p = Path(m).parts
                if len(p) == 3 and p[1] in ("SPY", "QQQ", "IWM") and p[2].endswith(".parquet"):
                    (d / "minute" / p[1]).mkdir(parents=True, exist_ok=True)
                    (d / "minute" / p[1] / p[2]).write_bytes(f.read(m))
        z.rename(d / (z.name + ".added"))
    elif z.is_dir():
        for r in ("SPY", "QQQ", "IWM"):
            if (z / r).is_dir() and not (d / "minute" / r).exists():
                shutil.move(str(z / r), str(d / "minute" / r))
sys.exit(subprocess.call([str(py), "-W", "ignore", "-m", "optbt.cli", "web", "--minute", str(d / "minute"), "--hourly", str(d / "hourly"), "--cboe", str(d / "cboe"), "--market", str(d / "market"),
                          "--runs", str(HERE / "runs/daily"), "--st-runs", str(HERE / "runs/structures"), "--reports", str(HERE / "runs/reports"), "--port", PORT], cwd=HERE))
