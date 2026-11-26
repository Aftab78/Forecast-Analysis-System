"""Helpers shared by the model services and api.py: JSON cleaning, period settings, metrics."""
import math
from datetime import datetime

import numpy as np
import pandas as pd

# Train / test split: the last `testSize` % of the history is held out, models are trained on the rest
# and forecast the held-out periods (Test MAPE). The future forecast is then made from the full history.
TEST_SIZE_MIN, TEST_SIZE_MAX, TEST_SIZE_DEFAULT = 10, 40, 20
MIN_TRAIN_ROWS = 8


def clean(obj):
    """Make numpy / pandas values JSON-safe (NaN and inf become null)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray, pd.Series, pd.Index)):
        return [clean(v) for v in list(obj)]
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.strftime("%Y-%m-%d") if not pd.isna(obj) else None
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if obj is pd.NaT:
        return None
    return obj


def series(index, values):
    return clean([{"date": d, "value": v} for d, v in zip(index, values)])


def data_period(time_freq):
    """Season length used by Holt-Winters / SARIMA for a pandas frequency."""
    if time_freq == "MS":
        return 12
    if time_freq == "D":
        return 7
    return 1


def test_rows(n_rows, test_size):
    """Number of held-out rows for a test size in % (0 = no split). Mirrors the UI's calculation."""
    if not test_size:
        return 0
    return max(1, int(n_rows * test_size / 100 + 0.5))


def remark(mape):
    if mape <= 20:
        return "Good"
    if mape <= 30:
        return "Satisfactory"
    return "Unsatisfactory"


def demand_metrics(actual, fitted):
    """Demand-planning metrics on the fitted (in-sample) period.

    WMAPE = sum|A - F| / sum|A| * 100, Bias % = sum(F - A) / sum(A) * 100 (+ = over-forecast),
    Tracking Signal = sum(A - F) / MAD (+ = under-forecast).
    """
    n = min(len(actual), len(fitted))
    a = np.asarray(actual, dtype=float)[:n]
    f = np.asarray(fitted, dtype=float)[:n]
    mask = np.isfinite(a) & np.isfinite(f)
    a, f = a[mask], f[mask]
    if len(a) == 0:
        return {"WMAPE": None, "Bias": None, "TrackingSignal": None}
    errors = a - f
    abs_actual = np.abs(a).sum()
    mad = np.abs(errors).mean()
    return {
        "WMAPE": np.abs(errors).sum() / abs_actual * 100 if abs_actual else None,
        "Bias": (f - a).sum() / a.sum() * 100 if a.sum() else None,
        "TrackingSignal": errors.sum() / mad if mad else 0.0,
    }
