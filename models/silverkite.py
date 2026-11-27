"""SilverKite (LinkedIn greykite): regression on trend, seasonality, holidays and changepoints.

greykite cannot be installed next to the app's other packages, so it lives in its own environment
(.venv-greykite, created by scripts/setup_silverkite_env.bat) and models/silverkite_worker.py runs there as a
subprocess. Set SILVERKITE_PYTHON to use an interpreter elsewhere.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORKER = Path(__file__).resolve().parent / "silverkite_worker.py"
_TIMEOUT = 600  # seconds

_SETUP_HINT = ("SilverKite needs its own Python environment. From the project folder run "
               "scripts\\setup_silverkite_env.bat (one-time), then retry.")


def _python():
    custom = os.environ.get("SILVERKITE_PYTHON")
    if custom:
        return Path(custom)
    sub = ("Scripts", "python.exe") if sys.platform == "win32" else ("bin", "python")
    return ROOT.joinpath(".venv-greykite", *sub)


def SilverKite_Model(step, train_data2, sales_column, time_freq):
    python = _python()
    if not python.exists():
        raise RuntimeError(f"{_SETUP_HINT} (interpreter not found: {python})")

    y = train_data2[sales_column].astype(float).to_numpy()
    request = {"ts": [d.strftime("%Y-%m-%d %H:%M:%S") for d in train_data2.index],
               "y": y.tolist(), "freq": time_freq, "horizon": int(step)}
    try:
        proc = subprocess.run([str(python), "-I", str(WORKER)], input=json.dumps(request), capture_output=True,
                              text=True, timeout=_TIMEOUT, cwd=str(ROOT))
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"SilverKite did not finish within {_TIMEOUT} s")
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError:
        tail = (proc.stderr or "").strip().splitlines()[-5:]
        raise RuntimeError(f"SilverKite worker failed (exit {proc.returncode}): " + " | ".join(tail) if tail
                           else f"SilverKite worker failed (exit {proc.returncode}). {_SETUP_HINT}")
    if "error" in result:
        raise RuntimeError(f"SilverKite: {result['error']}")

    forecast = np.asarray(result["forecast"], dtype=float)[:step]
    fitted = np.asarray(result["fitted"], dtype=float)
    if (y >= 0).all():   # demand data: no negative values
        forecast, fitted = np.clip(forecast, 0, None), np.clip(fitted, 0, None)
    return np.round(forecast, 3), fitted
