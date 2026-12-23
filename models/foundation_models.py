"""Pretrained transformer foundation models for time series: Chronos-Bolt and TimesFM.

Neither is trained on the user's data: each forecasts zero-shot from the history it is given.

    Chronos     Amazon Chronos-Bolt (small), runs locally on CPU. Weights download once from Hugging Face.
    TimesFM     Google TimesFM 2.5 (200M), runs locally on CPU. Weights download once from Hugging Face.

Fitted values are one-step-ahead predictions: for every date, the forecast made from the history before it
(prefixes are predicted in batches). TimesFM is slow per fitted date on CPU, so it fits only the most recent
120 dates. Dates without a model fit use the previous actual (naive forecast), so in-sample MAPE is never
flattered by copying the actual value itself.
"""
import threading

import numpy as np

from models import common  # noqa: F401  (warning filters)

_CHRONOS_MODEL = "amazon/chronos-bolt-small"
_TIMESFM_MODEL = "google/timesfm-2.5-200m-pytorch"
_MAX_CONTEXT = 512          # history fed to the local models (they were pretrained on contexts up to 2k+)
_BATCH = 128                # prefixes per batch when computing fitted values

_load_lock = threading.Lock()
_pipelines = {}


def _cached(name, loader):
    """Load each pretrained model once per process (thread-safe)."""
    with _load_lock:
        if name not in _pipelines:
            _pipelines[name] = loader()
        return _pipelines[name]


def _naive_fill(fitted, y):
    """Replace missing fitted values with the previous actual (first row keeps its actual)."""
    fitted = np.asarray(fitted, dtype=float)
    prev = np.concatenate([[y[0]], y[:-1]])
    return np.where(np.isfinite(fitted), fitted, prev)


def _finish(forecast, fitted, y):
    forecast, fitted = np.asarray(forecast, dtype=float), _naive_fill(fitted, y)
    if (y >= 0).all():   # demand data: no negative forecasts
        forecast, fitted = np.clip(forecast, 0, None), np.clip(fitted, 0, None)
    return np.round(forecast, 3), fitted


def _prefixes(y, last=None):
    """History before each of the last `last` dates (default: dates 1..n-1), each capped at _MAX_CONTEXT."""
    start = 1 if last is None else max(1, len(y) - last)
    return start, [y[max(0, i - _MAX_CONTEXT):i] for i in range(start, len(y))]


def _with_naive_head(start, values):
    """Fitted values for dates start..n-1, with NaN (-> naive fill) before `start`."""
    return [np.nan] * start + list(values)


# ---------------------------------------------------------------- Chronos-Bolt (local)

def _chronos():
    import torch
    from chronos import BaseChronosPipeline
    return BaseChronosPipeline.from_pretrained(_CHRONOS_MODEL, device_map="cpu", torch_dtype=torch.float32)


def Chronos_Model(step, train_data2, sales_column, time_freq):
    import torch
    pipe = _cached("chronos", _chronos)
    y = train_data2[sales_column].astype(float).to_numpy()
    with torch.inference_mode():
        q, _ = pipe.predict_quantiles(torch.tensor(y[-_MAX_CONTEXT:]), prediction_length=step, quantile_levels=[0.5])
        forecast = q[0, :, 0].numpy()
        start, ctx = _prefixes(y)
        values = []
        for i in range(0, len(ctx), _BATCH):
            q, _ = pipe.predict_quantiles([torch.tensor(c) for c in ctx[i:i + _BATCH]], prediction_length=1,
                                          quantile_levels=[0.5])
            values.extend(q[:, 0, 0].numpy().tolist())
    return _finish(forecast, _with_naive_head(start, values), y)


# ---------------------------------------------------------------- TimesFM 2.5 (local)

def _timesfm():
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(_TIMESFM_MODEL, torch_compile=False)
    model.compile(timesfm.ForecastConfig(max_context=_MAX_CONTEXT, max_horizon=256, normalize_inputs=True,
                                         use_continuous_quantile_head=True, fix_quantile_crossing=True,
                                         infer_is_positive=True))
    return model


_timesfm_lock = threading.Lock()   # forecast() reuses compiled buffers: one call at a time
_TIMESFM_FIT_LAST = 120            # ~0.6 s per fitted date on CPU: fit the most recent dates only


def TimesFM_Model(step, train_data2, sales_column, time_freq):
    model = _cached("timesfm", _timesfm)
    y = train_data2[sales_column].astype(float).to_numpy()
    with _timesfm_lock:
        point, _ = model.forecast(horizon=step, inputs=[y[-_MAX_CONTEXT:]])
        forecast = point[0, :step]
        start, ctx = _prefixes(y, last=_TIMESFM_FIT_LAST)
        values = []
        for i in range(0, len(ctx), _BATCH):
            point, _ = model.forecast(horizon=1, inputs=ctx[i:i + _BATCH])
            values.extend(point[:, 0].tolist())
    return _finish(forecast, _with_naive_head(start, values), y)
