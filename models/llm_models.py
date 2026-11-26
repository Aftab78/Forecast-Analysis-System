"""Pretrained time-series foundation models ("LLM models"): TimeGPT, Chronos-Bolt, TimesFM and TabPFN-TS.

None of them is trained on the user's data: each forecasts zero-shot from the history it is given.

    TimeGPT     Nixtla's hosted model (`nixtla` SDK). Needs NIXTLA_API_KEY; the series is sent to Nixtla's API.
    Chronos     Amazon Chronos-Bolt (small), runs locally on CPU. Weights download once from Hugging Face.
    TimesFM     Google TimesFM 2.5 (200M), runs locally on CPU. Weights download once from Hugging Face.
    TabPFN-TS   Prior Labs TabPFN for time series, local mode (regression on calendar / seasonal features).
                Needs a one-time license acceptance (TABPFN_TOKEN) to download its weights; data stays local.

Fitted values are one-step-ahead predictions: for every date, the forecast made from the history before it
(prefixes are predicted in batches). TimesFM and TabPFN-TS are slow per fitted date on CPU, so they fit only
the most recent 120 / 24 dates. Dates without a model fit use the previous actual (naive forecast), so
in-sample MAPE is never flattered by copying the actual value itself.
"""
import os
import threading

import numpy as np
import pandas as pd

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


# ---------------------------------------------------------------- TimeGPT (Nixtla API)

def TimeGPT_Model(step, train_data2, sales_column, time_freq, features=()):
    api_key = os.environ.get("NIXTLA_API_KEY")
    if not api_key:
        raise RuntimeError("TimeGPT needs a Nixtla API key: set the NIXTLA_API_KEY environment variable "
                           "and restart the backend (https://dashboard.nixtla.io).")
    from nixtla import NixtlaClient

    features = list(features or [])
    data = train_data2[[sales_column] + features].astype(float)
    y = data[sales_column].to_numpy()
    df = pd.DataFrame({"unique_id": "series", "ds": pd.DatetimeIndex(data.index), "y": y})
    for f in features:
        df[f] = data[f].to_numpy()

    client = NixtlaClient(api_key=api_key)
    kwargs = {"hist_exog_list": features} if features else {}
    try:
        out = client.forecast(df=df, h=step, freq=time_freq, add_history=True, **kwargs)
    except Exception as e:  # too little history for in-sample fitting: forecast only
        if "history" not in str(e).lower() and "size" not in str(e).lower():
            raise
        out = client.forecast(df=df, h=step, freq=time_freq, **kwargs)
    out["ds"] = pd.to_datetime(out["ds"])
    by_date = out.set_index("ds")["TimeGPT"]
    history = pd.DatetimeIndex(df["ds"])
    fitted = by_date.reindex(history).to_numpy(dtype=float)
    forecast = by_date[by_date.index > history[-1]].to_numpy(dtype=float)[:step]
    return _finish(forecast, fitted, y)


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


# ---------------------------------------------------------------- TabPFN-TS (local)

_TABPFN_FIT_LAST = 24   # one TabPFN pass per fitted date: fit the most recent dates only

_TABPFN_LICENSE = ("TabPFN-TS needs a one-time license acceptance before its weights can be downloaded: log in at "
                   "https://ux.priorlabs.ai, accept the license (Licenses tab), copy your API key from "
                   "https://ux.priorlabs.ai/account, set it as the TABPFN_TOKEN environment variable and restart "
                   "the backend. Inference runs locally; your data is not sent to Prior Labs.")


def _tabpfn():
    import tabpfn_time_series as tts
    return tts.TabPFNTSPipeline(tabpfn_mode=tts.TabPFNMode.LOCAL, compile=False)


def TabPFN_Model(step, train_data2, sales_column, time_freq):
    pipe = _cached("tabpfn", _tabpfn)
    y = train_data2[sales_column].astype(float).to_numpy()
    ts = pd.DatetimeIndex(train_data2.index)
    context = pd.DataFrame({"item_id": "series", "timestamp": ts, "target": y}).tail(_MAX_CONTEXT)

    start = max(2, len(y) - _TABPFN_FIT_LAST)   # each prefix needs a couple of rows to learn from
    prefixes = pd.concat([pd.DataFrame({"item_id": f"fit_{i}", "timestamp": ts[max(0, i - _MAX_CONTEXT):i],
                                        "target": y[max(0, i - _MAX_CONTEXT):i]}) for i in range(start, len(y))])
    try:
        from tabpfn.errors import TabPFNLicenseError
    except ImportError:   # older tabpfn
        TabPFNLicenseError = ()
    try:
        out = pipe.predict_df(context, prediction_length=step, quantiles=[0.5])
        fit_out = pipe.predict_df(prefixes, prediction_length=1, quantiles=[0.5]) if len(prefixes) else None
    except TabPFNLicenseError as e:
        raise RuntimeError(_TABPFN_LICENSE) from e

    forecast = out["target"].to_numpy(dtype=float)[:step]
    values = []
    if fit_out is not None:
        by_item = fit_out["target"].groupby(level=0).first()
        values = [float(by_item.get(f"fit_{i}", np.nan)) for i in range(start, len(y))]
    return _finish(forecast, _with_naive_head(start, values), y)
