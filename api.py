"""
FastAPI backend for the React interface (frontend/).

Each endpoint mirrors one tab of the Streamlit app (app.py / app_pages/*) and reuses the
same model and data-handling functions. Per-upload state that Streamlit kept in
st.session_state is kept here in an in-memory store keyed by a session id.

Every endpoint is async: blocking work (pandas, model training, SQLite, Excel) runs in a worker
thread, so one long forecast never blocks other requests. Each forecasting model is also its own
service under /api/models/{model} (see the `services` package; interactive docs at /docs).

Run:  uvicorn api:app --port 8000
"""
import io
import uuid
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy.stats import gaussian_kde, pearsonr, spearmanr
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, pacf

from missing_handler import mean_case, median_case, mode_case, forward_fill_case, backward_fill_case
from missing_handler import linear_interpolation_case, k_nearest_case, random_forest_case, choose_best_method
from holtwinter import additive
from model_selection import forecast_model_selection_algorithm
from models import Holt_Winters_Model
from services.base import ModelInput
from services.common import MIN_TRAIN_ROWS, TEST_SIZE_DEFAULT, TEST_SIZE_MAX, TEST_SIZE_MIN
from services.common import clean as _clean, data_period as _data_period, series as _series
from services.forecasting import ForecastInputError, ModelExecutionError, run_forecast, runs_per_model
from services.progress import ForecastProgress
from services.registry import ROUTERS, SPECS, catalog
import transactions_db

ROOT = Path(__file__).parent
TEMPLATE_PATH = ROOT / "input" / "data_template.csv"
FRONTEND_DIST = ROOT / "frontend" / "dist"

MISSING_METHODS = ["Mean", "Median", "Mode", "Forward Fill", "Backward Fill", "Linear Interpolation",
                   "K-Nearest", "Random Forest", "Best Fill", "Drop Rows"]
OUTLIER_STRATEGIES = ["Do Nothing", "IQR Outliers", "Cap Outliers"]

UNIVARIATE_MODELS = {
    "Statistics Model": ["Holt-Winters", "ARIMA", "SARIMA"],
    "Regression Model": ["Linear Regression", "Poly Regression"],
    "ML Model": ["Random Forest", "SV Regression", "XGboost Regression", "Voting Regression", "PROPHET",
                 "SilverKite"],
    "DL Model": ["RNN", "CNN", "LSTM"],
    "Neural Forecast Model": ["NHITS", "NBEATS", "MLP", "TCN", "StemGNN", "DeepAR"],
    "Transformer Model": ["Lagllama", "Lagllama_Tuned", "Chronos", "TimesFM"],
}
MULTIVARIATE_MODELS = {
    "ML Model": ["Random Forest", "XGboost Regression", "Voting Regression", "PROPHET"],
    "DL Model": ["RNN", "CNN", "LSTM"],
    "Neural Forecast Model": ["NHITS", "MLP", "TCN", "DeepAR"],   # NBEATS / StemGNN take no exogenous inputs
}

app = FastAPI(title="Time Series Forecasting System API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
for _router in ROUTERS:   # POST /api/models/{model}: one service per forecasting model
    app.include_router(_router)


@app.middleware("http")
async def revalidate_images(request, call_next):
    # Make the browser re-check images (logo, icon) so a replaced file shows up without a hard refresh
    response = await call_next(request)
    if request.url.path.startswith("/images/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# session id -> state (replaces st.session_state)
SESSIONS = {}

transactions_db.init_db()


# ---------------------------------------------------------------- helpers

def _session(sid):
    if sid not in SESSIONS:
        raise HTTPException(404, "Session not found. Please upload the data again.")
    return SESSIONS[sid]


def _require(state, key, message):
    if state.get(key) is None:
        raise HTTPException(400, message)
    return state[key]


def _period_config(time_freq):
    if time_freq == 'MS':
        return {"label": "Forecast Periods (Months)", "min": 1, "max": 6, "default": 3}
    if time_freq == 'D':
        return {"label": "Forecast Periods (Days)", "min": 1, "max": 30, "default": 15}
    return {"label": "Forecast Periods (Years)", "min": 1, "max": 12, "default": 6}


def _iqr_bounds(values):
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def _pct_change(now, before):
    return (now - before) / abs(before) * 100 if before else None


def _data_kpis(series):
    """KPIs of the cleaned series, stored with each transaction."""
    values = series.dropna()
    if values.empty:
        return {"Observations": 0}
    peak_date = values.idxmax()
    return {
        "Observations": len(values),
        "StartDate": values.index[0].strftime("%Y-%m-%d"),
        "EndDate": values.index[-1].strftime("%Y-%m-%d"),
        "Total": values.sum(),
        "Average": values.mean(),
        "Minimum": values.min(),
        "Latest": values.iloc[-1],
        "LatestChangePct": _pct_change(values.iloc[-1], values.iloc[-2]) if len(values) > 1 else None,
        "Peak": values.max(),
        "PeakDate": peak_date.strftime("%Y-%m-%d"),
    }


def _band(value, rules, default):
    for test, label in rules:
        if value is not None and test(value):
            return label
    return default


def _model_kpis(model, actual):
    """Dashboard KPIs of one model result (same bands as the Dashboard scorecard)."""
    k = model["metrics"]
    horizon = len(model["forecast"])
    forecast_total = float(np.nansum([p["value"] for p in model["forecast"] if p["value"] is not None]))
    prior_total = float(actual.dropna().iloc[-horizon:].sum()) if horizon else None
    wmape, bias, ts = k.get("WMAPE"), k.get("Bias"), k.get("TrackingSignal")
    return {
        "MAE": k["MAE"], "MAPE": k["MAPE"], "RMSE": k["RMSE"], "R2": k["R2"], "Remark": k["Remark"],
        "WMAPE": wmape, "Bias": bias, "TrackingSignal": ts,
        "TrainMAPE": k.get("TrainMAPE"), "TestMAPE": k.get("TestMAPE"),
        "WMAPEStatus": _band(wmape, [(lambda v: v < 15, "Excellent"), (lambda v: v <= 25, "Good")],
                             "Needs improvement" if wmape is not None else None),
        "BiasStatus": _band(bias, [(lambda v: v > 5, "Over-forecast"), (lambda v: v < -5, "Under-forecast")],
                            "Balanced" if bias is not None else None),
        "TrackingSignalStatus": _band(ts, [(lambda v: v > 4, "Out of control - under-forecasting"),
                                           (lambda v: v < -4, "Out of control - over-forecasting")],
                                      "In control" if ts is not None else None),
        "ForecastHorizon": horizon,
        "ForecastTotal": forecast_total,
        "ForecastChangePct": _pct_change(forecast_total, prior_total) if prior_total is not None else None,
    }


# ---------------------------------------------------------------- sidebar: template + upload + selection

@app.get("/api/template")
async def download_template():
    return FileResponse(TEMPLATE_PATH, media_type="text/csv", filename="data_template.csv")


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    content = await file.read()
    return await run_in_threadpool(_ingest_upload, file.filename, content)


def _ingest_upload(filename, content):
    try:
        raw = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(400, f"Could not read CSV: {e}")
    for col in raw.select_dtypes(include=["int64", "object"]):  # Check for potential numbers stored as text
        try:
            raw[col] = raw[col].astype(float)
        except ValueError:
            pass  # Skip non-convertible columns

    columns = list(raw.columns)
    info = {"columns": columns, "dateColumn": columns[0], "hierarchical": len(columns) > 4}
    if info["hierarchical"]:
        region_column, sku_column, type_column = columns[1], columns[2], columns[3]
        info.update({
            "regionColumn": region_column,
            "skuColumn": sku_column,
            "typeColumn": type_column,
            "regions": raw[region_column].unique().tolist(),
            "skusByRegion": {str(r): raw[raw[region_column] == r][sku_column].unique().tolist()
                             for r in raw[region_column].unique()},
            "types": raw[type_column].unique().tolist(),
            "valueColumn": columns[4],
            "featureOptions": columns[5:],
        })
    else:
        info.update({"valueColumn": columns[-1], "featureOptions": []})

    upload_id = transactions_db.create_upload(filename, content, raw, info)
    sid = uuid.uuid4().hex
    SESSIONS[sid] = {"raw": raw, "info": info, "upload_id": upload_id}
    return _clean({"sessionId": sid, **info})


class SelectRequest(BaseModel):
    sessionId: str
    region: Optional[str] = None
    sku: Optional[str] = None
    type: Optional[str] = None
    features: List[str] = []


@app.post("/api/select")
async def select(req: SelectRequest):
    return await run_in_threadpool(_select, req)


def _select(req: SelectRequest):
    state = _session(req.sessionId)
    info = state["info"]
    data = state["raw"].copy()
    date_column, value_column = info["dateColumn"], info["valueColumn"]
    features = [f for f in req.features if f in info["featureOptions"]]

    if info["hierarchical"]:
        rc, sc, tc = info["regionColumn"], info["skuColumn"], info["typeColumn"]
        data = data[(data[rc].astype(str) == str(req.region)) &
                    (data[sc].astype(str) == str(req.sku)) &
                    (data[tc].astype(str) == str(req.type))]
        data = data[[date_column, rc, sc, tc, value_column] + features]
        if data.empty:
            raise HTTPException(400, "No rows match the selected Region / SKU / Type.")

    data[date_column] = pd.to_datetime(data[date_column], format="%d-%m-%Y", errors="coerce")
    data = data.set_index(date_column).sort_index()
    time_freq = pd.infer_freq(data.index) if len(data) >= 3 else None

    state.update({"data": data, "features": features, "time_freq": time_freq,
                  "selection": {"region": req.region, "sku": req.sku, "type": req.type, "features": features},
                  "missing_handled_data": None, "cleaned_data": None, "forecast_excel": None})

    table = data.reset_index()
    table[date_column] = table[date_column].astype(str)
    return _clean({
        "rows": table.to_dict(orient="records"),
        "columns": list(table.columns),
        "timeFreq": time_freq,
        "missingCount": int(data.isnull().sum().sum()),
    })


# ---------------------------------------------------------------- tab 2: missing handling

class MissingRequest(BaseModel):
    sessionId: str
    method: str = "Mean"


@app.post("/api/missing")
async def handle_missing(req: MissingRequest):
    return await run_in_threadpool(_handle_missing, req)


def _handle_missing(req: MissingRequest):
    state = _session(req.sessionId)
    data = _require(state, "data", "Please upload data first.").copy()
    value_column = state["info"]["valueColumn"]
    has_missing = data.isnull().sum().sum() > 0

    if not has_missing:
        handled = data
    elif req.method == "Drop Rows":
        handled = data.dropna()
    else:
        handlers = {"Mean": mean_case, "Median": median_case, "Mode": mode_case,
                    "Forward Fill": forward_fill_case, "Backward Fill": backward_fill_case,
                    "Linear Interpolation": linear_interpolation_case, "K-Nearest": k_nearest_case,
                    "Random Forest": random_forest_case, "Best Fill": choose_best_method}
        if req.method not in handlers:
            raise HTTPException(400, f"Unknown imputation method: {req.method}")
        handled = handlers[req.method](data)

    state.update({"missing_handled_data": handled, "cleaned_data": None, "missing_method": req.method})
    return _clean({
        "hasMissing": bool(has_missing),
        "methods": MISSING_METHODS,
        "original": _series(data.index, data[value_column]),
        "handled": _series(handled.index, handled[value_column]),
    })


# ---------------------------------------------------------------- tab 3: anomaly handling

class AnomalyRequest(BaseModel):
    sessionId: str
    strategy: str = "Do Nothing"


@app.post("/api/anomaly")
async def handle_anomaly(req: AnomalyRequest):
    return await run_in_threadpool(_handle_anomaly, req)


def _handle_anomaly(req: AnomalyRequest):
    state = _session(req.sessionId)
    data = _require(state, "missing_handled_data", "Please handle missing values first.").copy()
    value_column = state["info"]["valueColumn"]

    lower_bound, upper_bound = _iqr_bounds(data[value_column])
    outliers = data[(data[value_column] < lower_bound) | (data[value_column] > upper_bound)]
    if not outliers.empty:
        if req.strategy == "IQR Outliers":
            data = data[(data[value_column] >= lower_bound) & (data[value_column] <= upper_bound)]
        elif req.strategy == "Cap Outliers":
            data[value_column] = np.clip(data[value_column], lower_bound, upper_bound)

    state.update({"cleaned_data": data, "forecast_excel": None,
                  "anomaly_strategy": req.strategy})
    return _clean({
        "hasOutliers": not outliers.empty,
        "outlierCount": len(outliers),
        "strategies": OUTLIER_STRATEGIES,
        "series": _series(data.index, data[value_column]),
        "lowerBound": lower_bound,
        "upperBound": upper_bound,
    })


# ---------------------------------------------------------------- tab 4: statistical analysis

def _correlogram(fn, values, nlags):
    nlags = min(nlags, len(values) // 2 - 1) if fn is pacf else min(nlags, len(values) - 1)
    if nlags < 1:
        return []
    corr, confint = fn(values, nlags=nlags, alpha=0.05)
    # Same as statsmodels plot_acf / plot_pacf: confidence band centred on zero
    return _clean([{"lag": i, "value": corr[i], "lower": confint[i][0] - corr[i], "upper": confint[i][1] - corr[i]}
                   for i in range(len(corr))])


@app.get("/api/analysis/{sid}")
async def analysis(sid: str):
    return await run_in_threadpool(_analysis, sid)


def _analysis(sid: str):
    state = _session(sid)
    data = _require(state, "cleaned_data", "Please clean data in the 'Anomaly Handling' tab.").copy()
    value_column = state["info"]["valueColumn"]
    data_period = _data_period(state["time_freq"])

    try:
        # Additive Holt-Winters when the series has zero/negative values, multiplicative otherwise
        contains_zero = (data[value_column] <= 0).any()
        _, model_fit = Holt_Winters_Model(3, data[value_column], 'add' if contains_zero else 'mul', data_period)
        alpha = round(model_fit.params['smoothing_level'], 4)
        beta = round(model_fit.params['smoothing_trend'], 4)
        gamma = round(model_fit.params['smoothing_seasonal'], 4)

        forecast2, level, trend, season, _ = additive(data[value_column], data_period, 1, alpha, beta, gamma)
        last = len(forecast2) - 1
        t = trend[last] * beta if beta <= 0.0001 else trend[last]
        bifurcation = {"forecast": round(forecast2[last]), "level": round(level[last]),
                       "trend": round(t), "season": round(season[last])}

        decomposition = seasonal_decompose(data[value_column], model="Additive", period=data_period)
    except Exception as e:
        raise HTTPException(500, f"Statistical analysis failed: {e}")

    values = data[value_column].reset_index(drop=True)
    ma3 = values.rolling(window=3).mean()

    counts, edges = np.histogram(values.dropna(), bins=15)
    centers = (edges[:-1] + edges[1:]) / 2
    try:
        # KDE scaled to the histogram counts, like seaborn histplot(kde=True)
        kde = gaussian_kde(values.dropna())(centers) * len(values.dropna()) * (edges[1] - edges[0])
    except Exception:
        kde = [None] * len(centers)

    return _clean({
        "params": {"alpha": alpha, "beta": beta, "gamma": gamma},
        "bifurcation": bifurcation,
        "decomposition": [{"date": d, "trend": tr, "seasonal": se, "resid": re}
                          for d, tr, se, re in zip(data.index, decomposition.trend,
                                                   decomposition.seasonal, decomposition.resid)],
        "acf": _correlogram(acf, values, 12),
        "pacf": _correlogram(pacf, values, 12),
        "movingAverage": [{"date": d, "value": v, "ma3": m} for d, v, m in zip(data.index, values, ma3)],
        "histogram": [{"bin": f"{edges[i]:.1f}-{edges[i + 1]:.1f}", "center": centers[i], "count": counts[i],
                       "kde": kde[i]} for i in range(len(counts))],
    })


# ---------------------------------------------------------------- tab 4: demand driver correlation

CORR_MAX_LAG = 12


def _corr_strength(r):
    a = abs(r) if r is not None and np.isfinite(r) else 0
    return "Strong" if a >= 0.7 else "Moderate" if a >= 0.4 else "Weak" if a >= 0.2 else "Negligible"


def _safe_corr(fn, x, y):
    """(coefficient, p-value) on the rows where both are present; (None, None) if undefined."""
    mask = x.notna() & y.notna()
    if mask.sum() < 3 or x[mask].nunique() < 2 or y[mask].nunique() < 2:
        return None, None
    r, p = fn(x[mask], y[mask])
    return (float(r), float(p)) if np.isfinite(r) else (None, None)


def _driver_frame(state):
    """Cleaned target joined (by date) with every numeric feature column of the selected series."""
    info = state["info"]
    cleaned = _require(state, "cleaned_data", "Please clean data in the 'Anomaly Handling' tab.")
    value_column, date_column = info["valueColumn"], info["dateColumn"]
    raw = state["raw"]
    if info["hierarchical"]:
        sel = state.get("selection") or {}
        raw = raw[(raw[info["regionColumn"]].astype(str) == str(sel.get("region"))) &
                  (raw[info["skuColumn"]].astype(str) == str(sel.get("sku"))) &
                  (raw[info["typeColumn"]].astype(str) == str(sel.get("type")))]
    options = info.get("featureOptions", [])
    numeric = [f for f in options if pd.api.types.is_numeric_dtype(raw[f])]
    skipped = [f for f in options if f not in numeric]
    feats = raw[[date_column] + numeric].copy()
    feats[date_column] = pd.to_datetime(feats[date_column], format="%d-%m-%Y", errors="coerce")
    feats = feats.dropna(subset=[date_column]).groupby(date_column).mean()
    frame = cleaned[[value_column]].join(feats, how="left")
    return frame, value_column, numeric, skipped


def _correlation(sid: str):
    state = _session(sid)
    frame, target, numeric, skipped = _driver_frame(state)
    y = frame[target].astype(float)
    selected = set(state.get("features") or [])
    max_lag = max(0, min(CORR_MAX_LAG, len(frame) // 5))   # long lags on short series are mostly noise

    drivers = []
    for f in numeric:
        x = frame[f].astype(float)
        r, p = _safe_corr(pearsonr, x, y)
        rho, _ = _safe_corr(spearmanr, x, y)
        r_change, p_change = _safe_corr(pearsonr, x.diff(), y.diff())
        # Lead/lag: feature k periods earlier against demand now (k > 0 = the feature leads demand)
        # Bonferroni: testing max_lag + 1 lags at 5% each would turn up a chance "lead" far too often
        lag_alpha = 0.05 / (max_lag + 1)
        lags = []
        for k in range(max_lag + 1):
            rk, pk = _safe_corr(pearsonr, x.shift(k), y)
            lags.append({"lag": k, "value": rk, "significant": pk is not None and pk < lag_alpha})
        # strongest significant lag only: an insignificant "best" lag would be chance, not a lead time
        valid = [l for l in lags if l["value"] is not None and l["significant"]]
        best = max(valid, key=lambda l: abs(l["value"])) if valid else None
        drivers.append({
            "feature": f, "pearson": r, "pValue": p, "significant": p is not None and p < 0.05,
            "spearman": rho, "changeCorr": r_change,
            "changeSignificant": p_change is not None and p_change < 0.05,
            "strength": _corr_strength(r), "direction": None if r is None else ("Positive" if r >= 0 else "Negative"),
            "bestLag": best["lag"] if best else None, "bestLagCorr": best["value"] if best else None,
            "observations": int((x.notna() & y.notna()).sum()), "missing": int(x.isna().sum()),
            "selected": f in selected, "lags": lags,
            "scatter": [{"date": d.strftime("%Y-%m-%d"), "x": xv, "y": yv}
                        for d, xv, yv in zip(frame.index, x, y) if pd.notna(xv) and pd.notna(yv)],
        })
    drivers.sort(key=lambda d: -abs(d["pearson"]) if d["pearson"] is not None else 1)

    cols = [target] + numeric
    matrix = frame[cols].astype(float).corr() if numeric else pd.DataFrame()
    return _clean({
        "target": target, "observations": int(y.notna().sum()), "maxLag": max_lag,
        "drivers": drivers, "skipped": skipped,
        "matrix": {"columns": cols, "values": matrix.values.tolist() if numeric else []},
    })


@app.get("/api/correlation/{sid}")
async def correlation(sid: str):
    return await run_in_threadpool(_correlation, sid)


# ---------------------------------------------------------------- tab 5: forecasting

@app.get("/api/models")
async def list_model_services():
    """Every forecasting model service and its endpoint."""
    return catalog()


@app.get("/api/forecast/options/{sid}")
async def forecast_options(sid: str):
    return await run_in_threadpool(_forecast_options, sid)


def _forecast_options(sid: str):
    state = _session(sid)
    data = _require(state, "cleaned_data", "Please clean data in the 'Anomaly Handling' tab.")
    info, features = state["info"], state["features"]
    data2 = data.reset_index()

    sel_model = forecast_model_selection_algorithm(
        data2[[info["dateColumn"], info["valueColumn"]] + features], _data_period(state["time_freq"]))
    multivariate = len(features) > 0
    suggested = sel_model["ML"] + sel_model["DL"] if multivariate else sel_model["STATS"] + sel_model["ML"] + sel_model["DL"]
    return _clean({
        "multivariate": multivariate,
        "suggested": suggested,
        "periods": _period_config(state["time_freq"]),
        "modelGroups": MULTIVARIATE_MODELS if multivariate else UNIVARIATE_MODELS,
        "observations": len(data),
        "split": {"min": TEST_SIZE_MIN, "max": TEST_SIZE_MAX, "default": TEST_SIZE_DEFAULT, "minTrain": MIN_TRAIN_ROWS},
    })


class ForecastRequest(BaseModel):
    sessionId: str
    periods: int
    models: List[str]
    testSize: float = 0  # % of the history held out as a test set; 0 = train on all data only
    runId: Optional[str] = None  # client-chosen id, echoed by /api/forecast/progress so stale runs are ignored


@app.post("/api/forecast")
async def forecast(req: ForecastRequest):
    state = _session(req.sessionId)
    data = _require(state, "cleaned_data", "Please clean data in the 'Anomaly Handling' tab.").copy()
    info = state["info"]
    unknown = [m for m in req.models if m not in SPECS]
    if unknown:
        raise HTTPException(400, f"Unknown model(s): {', '.join(unknown)}")
    inp = ModelInput(data, info["valueColumn"], info["dateColumn"], state["features"], state["time_freq"])
    progress = ForecastProgress(req.runId, req.models, runs_per_model(len(data), req.testSize))
    state["progress"] = progress

    # All selected models (and their train/test runs) train concurrently in worker threads;
    # each model reports to `progress` as soon as it completes (polled via /api/forecast/progress)
    try:
        result = await run_forecast([SPECS[m] for m in req.models], inp, req.periods, req.testSize, progress)
        # Excel export + transaction storage are blocking I/O: keep them off the event loop too
        response = await run_in_threadpool(_store_forecast, state, req, inp, result)
    except ForecastInputError as e:
        progress.finish(str(e))
        raise HTTPException(400, str(e))
    except ModelExecutionError as e:
        progress.finish(str(e))
        raise HTTPException(500, f"Model execution failed: {e}")
    except Exception as e:
        progress.finish(str(e))
        raise
    progress.finish()
    return response


@app.get("/api/forecast/progress/{sid}")
async def forecast_progress(sid: str):
    """Per-model status of the session's current (or last) forecast run, for the Training Status card."""
    progress = _session(sid).get("progress")
    if progress is None:
        return {"runId": None, "status": "idle", "error": None, "elapsed": 0, "total": 0, "completed": 0, "models": []}
    return _clean(progress.snapshot())


def _store_forecast(state, req, inp, result):
    data, value_column, features = inp.data, inp.value_column, inp.features
    actual = inp.y
    label_columns = [c for c in data.columns if c != value_column and c not in features][:3]
    models_out = [m.record for m in result.models]

    download_frames = []
    for m in result.models:
        k = m.record["metrics"]
        frame = pd.DataFrame(index=result.forecast_index)
        for col in label_columns:
            frame[col] = data[col].iloc[0]
        frame["Model"] = m.record["model"]
        frame["Forecast Qty"] = np.round(m.forecast, 0)
        frame["MAE"], frame["MAPE"] = round(float(k["MAE"]), 2), round(float(k["MAPE"]), 2)
        frame["RMSE"], frame["R²"] = round(float(k["RMSE"]), 2), round(float(k["R2"]), 2)
        if result.n_test:
            for key, label in (("TrainMAPE", "Train MAPE"), ("TestMAPE", "Test MAPE")):
                v = m.split_metrics.get(key)
                frame[label] = round(float(v), 2) if v is not None else None
        download_frames.append(frame)

    download_df = pd.concat(download_frames).reset_index().rename(columns={"index": "Date"})
    download_df["Date"] = download_df["Date"].dt.strftime("%d-%m-%Y")
    excel_buffer = io.BytesIO()
    download_df.to_excel(excel_buffer, index=False, engine='openpyxl')
    state["forecast_excel"] = excel_buffer.getvalue()

    # Save the run as a transaction (uploaded data x scenario) for the Dashboard.
    # With a test set, models are ranked by Test MAPE (accuracy on unseen data); otherwise by in-sample MAPE.
    rank_key = result.rank_key
    scored = [m for m in models_out if m["metrics"].get(rank_key) is not None]
    best_model = min(scored, key=lambda m: m["metrics"][rank_key])["model"] if scored else None
    model_kpis = {m["model"]: _clean(_model_kpis(m, actual)) for m in models_out}
    if best_model:
        model_kpis[best_model]["IsBest"] = 1
    settings = {"time_freq": inp.time_freq, "missing_method": state.get("missing_method"),
                "anomaly_strategy": state.get("anomaly_strategy"), "periods": req.periods,
                "test_size": req.testSize if result.n_test else 0}
    transaction_id = transactions_db.save_transaction(
        state["upload_id"], state.get("selection", {}), settings, req.models,
        _clean(_series(data.index, actual)), _clean(_data_kpis(actual)), models_out, best_model, model_kpis)

    return _clean({
        "transaction": transactions_db.get_transaction(transaction_id),
        "valueColumn": value_column,
        "actual": _series(data.index, actual),
        "models": models_out,
        "split": result.split,
    })


# ---------------------------------------------------------------- tab 6: dashboard (stored transactions)

@app.get("/api/transactions")
async def list_transactions():
    return _clean(await run_in_threadpool(transactions_db.list_transactions))


@app.get("/api/transactions/{transaction_id}/dashboard")
async def transaction_dashboard(transaction_id: str):
    result = await run_in_threadpool(transactions_db.get_dashboard, transaction_id)
    if result is None:
        raise HTTPException(404, f"Transaction {transaction_id} not found.")
    return _clean(result)


@app.get("/api/forecast/download/{sid}")
async def download_forecast(sid: str):
    content = _require(_session(sid), "forecast_excel", "Run a forecast first.")
    return StreamingResponse(
        io.BytesIO(content),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="forecast_result.xlsx"'},
    )


# ---------------------------------------------------------------- static files

app.mount("/images", StaticFiles(directory=ROOT / "images"), name="images")
if FRONTEND_DIST.exists():
    # Serve the built React app (npm run build) from the same origin as the API
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
