"""
FastAPI backend for the React interface (frontend/).

Each endpoint mirrors one tab of the Streamlit app (app.py / app_pages/*) and reuses the
same model and data-handling functions. Per-upload state that Streamlit kept in
st.session_state is kept here in an in-memory store keyed by a session id.

Run:  uvicorn api:app --port 8000
"""
import io
import math
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy.stats import gaussian_kde
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, pacf

from missing_handler import mean_case, median_case, mode_case, forward_fill_case, backward_fill_case
from missing_handler import linear_interpolation_case, k_nearest_case, random_forest_case, choose_best_method
from holtwinter import additive
from model_selection import forecast_model_selection_algorithm
from models import cal_mape, evaluate_arima_order, evaluate_sarima_order
from models import ARIMA_Model, SARIMA_Model, Holt_Winters_Model, RFR_Model, XGBR_Model, Voting_Model, SVR_Model
from models import CNN_Model, RNN_Model, LSTM_Model, PROPHET_Model, Lagllama_Model, Lagllama_Model_Tuned
import transactions_db

ROOT = Path(__file__).parent
TEMPLATE_PATH = ROOT / "input" / "data_template.csv"
FRONTEND_DIST = ROOT / "frontend" / "dist"

MISSING_METHODS = ["Mean", "Median", "Mode", "Forward Fill", "Backward Fill", "Linear Interpolation",
                   "K-Nearest", "Random Forest", "Best Fill", "Drop Rows"]
OUTLIER_STRATEGIES = ["Do Nothing", "IQR Outliers", "Cap Outliers"]

UNIVARIATE_MODELS = {
    "Statistics Model": ["Holt-Winters", "ARIMA", "SARIMA"],
    "ML Model": ["Random Forest", "SV Regression", "XGboost Regression", "Voting Regression"],
    "DL Model": ["RNN", "CNN", "PROPHET", "LSTM"],
    "Transformer Model": ["Lagllama", "Lagllama_Tuned"],
}
MULTIVARIATE_MODELS = {
    "ML Model": ["Random Forest", "XGboost Regression", "Voting Regression"],
    "DL Model": ["RNN", "CNN", "PROPHET", "LSTM"],
}

app = FastAPI(title="Time Series Forecasting System API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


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

def _clean(obj):
    """Make numpy / pandas values JSON-safe (NaN and inf become null)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray, pd.Series, pd.Index)):
        return [_clean(v) for v in list(obj)]
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.strftime("%Y-%m-%d") if not pd.isna(obj) else None
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if obj is pd.NaT:
        return None
    return obj


def _series(index, values):
    return _clean([{"date": d, "value": v} for d, v in zip(index, values)])


def _session(sid):
    if sid not in SESSIONS:
        raise HTTPException(404, "Session not found. Please upload the data again.")
    return SESSIONS[sid]


def _require(state, key, message):
    if state.get(key) is None:
        raise HTTPException(400, message)
    return state[key]


def _data_period(time_freq):
    if time_freq == 'MS':
        return 12
    if time_freq == 'D':
        return 7
    return 1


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


def _remark(mape):
    if mape <= 20:
        return "Good"
    if mape <= 30:
        return "Satisfactory"
    return "Unsatisfactory"


def _demand_metrics(actual, fitted):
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
def download_template():
    return FileResponse(TEMPLATE_PATH, media_type="text/csv", filename="data_template.csv")


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    content = await file.read()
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

    upload_id = transactions_db.create_upload(file.filename, content, raw, info)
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
def select(req: SelectRequest):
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
def handle_missing(req: MissingRequest):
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
def handle_anomaly(req: AnomalyRequest):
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
def analysis(sid: str):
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


# ---------------------------------------------------------------- tab 5: forecasting

@app.get("/api/forecast/options/{sid}")
def forecast_options(sid: str):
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
    })


class ForecastRequest(BaseModel):
    sessionId: str
    periods: int
    models: List[str]


def _run_models(model_type, forecast_periods, data, value_column, date_column, value_columns, time_freq):
    """Port of the run_model() closure in app_pages/forecasting.py."""
    data_period = _data_period(time_freq)
    end_date_obj = datetime.strptime(data.index[-1].strftime('%d-%m-%Y'), '%d-%m-%Y')
    results = []  # (model name, forecast, fitted, lag-llama metrics or None)

    if "Holt-Winters" in model_type:
        contains_zero = (data[value_column] <= 0).any()
        forecast, model_fit = Holt_Winters_Model(forecast_periods, data[value_column],
                                                 'add' if contains_zero else 'mul', data_period)
        results.append(('HWADD' if contains_zero else 'HWMUL', forecast, model_fit.fittedvalues, None))
    if "ARIMA" in model_type:
        best_pqd = evaluate_arima_order(data[value_column])
        forecast, model_fit = ARIMA_Model(forecast_periods, data[value_column], best_pqd)
        results.append(('ARIMA', forecast, model_fit.fittedvalues, None))
    if "SARIMA" in model_type:
        best_pdq, best_seasonal_pdq = evaluate_sarima_order(data[value_column], data_period)
        forecast, model_fit = SARIMA_Model(forecast_periods, data[value_column], best_pdq, best_seasonal_pdq)
        results.append(('SARIMA', forecast, model_fit.fittedvalues, None))
    if "Random Forest" in model_type:
        forecast, _, fitted = RFR_Model(forecast_periods, end_date_obj, data, value_column, date_column, value_columns)
        results.append(('Random Forest', forecast, fitted, None))
    if "SV Regression" in model_type:
        forecast, _, fitted = SVR_Model(forecast_periods, end_date_obj, data, value_column, date_column)
        results.append(('SV Regression', forecast, fitted, None))
    if "XGboost Regression" in model_type:
        forecast, _, fitted = XGBR_Model(forecast_periods, end_date_obj, data, value_column, date_column, value_columns)
        results.append(('XGboost Regression', forecast, fitted, None))
    if "Voting Regression" in model_type:
        forecast, _, fitted = Voting_Model(forecast_periods, end_date_obj, data, value_column, date_column, value_columns)
        results.append(('Voting Regression', forecast, fitted, None))
    if "LSTM" in model_type:
        forecast, _, fitted = LSTM_Model(forecast_periods, end_date_obj, data, value_column, date_column, value_columns)
        results.append(('LSTM', forecast, fitted, None))
    if "Lagllama" in model_type:
        forecast, _, fitted, mae, mape, rmse = Lagllama_Model(forecast_periods, end_date_obj, data, value_column,
                                                              date_column, time_freq)
        results.append(('Lag-llama', forecast, fitted, (mae, mape, rmse)))
    if "Lagllama_Tuned" in model_type:
        forecast, _, fitted, mae, mape, rmse = Lagllama_Model_Tuned(forecast_periods, end_date_obj, data, value_column,
                                                                    date_column, time_freq)
        results.append(('Lag-llama-Tuned', forecast, fitted, (mae, mape, rmse)))
    if "PROPHET" in model_type:
        forecast, _, fitted = PROPHET_Model(forecast_periods, end_date_obj, data, value_column, date_column, time_freq,
                                            value_columns=value_columns)
        results.append(('PROPHET', forecast, fitted, None))
    if "CNN" in model_type:
        forecast, _, fitted = CNN_Model(forecast_periods, end_date_obj, data, value_column, date_column)
        results.append(('CNN', forecast, fitted, None))
    if "RNN" in model_type:
        forecast, _, fitted = RNN_Model(forecast_periods, end_date_obj, data, value_column, date_column)
        results.append(('RNN', forecast, fitted, None))
    return results


@app.post("/api/forecast")
def forecast(req: ForecastRequest):
    state = _session(req.sessionId)
    data = _require(state, "cleaned_data", "Please clean data in the 'Anomaly Handling' tab.").copy()
    info, features, time_freq = state["info"], state["features"], state["time_freq"]
    date_column, value_column = info["dateColumn"], info["valueColumn"]
    if not req.models:
        raise HTTPException(400, "Select at least one model.")
    if time_freq is None:
        raise HTTPException(400, "Could not infer the time frequency of the data, so forecast dates cannot be built.")

    try:
        results = _run_models(req.models, req.periods, data, value_column, date_column, features, time_freq)
    except Exception as e:
        raise HTTPException(500, f"Model execution failed: {e}")

    actual = data[value_column]
    forecast_index = pd.date_range(start=data.index[-1] + pd.DateOffset(1), periods=req.periods, freq=time_freq)
    label_columns = [c for c in data.columns if c != value_column and c not in features][:3]

    models_out, download_frames = [], []
    for m_name, fc, fitted, lag_metrics in results:
        fc = np.asarray(fc, dtype=float).ravel()
        fitted = np.asarray(fitted, dtype=float).ravel()
        if lag_metrics is not None:
            mae, mape, rmse = lag_metrics
            r2 = 1 - (mape / 100)
        else:
            mae = mean_absolute_error(actual, fitted)
            mape = cal_mape(actual, fitted, len(fitted))
            rmse = np.sqrt(mean_squared_error(actual, fitted))
            r2 = r2_score(actual, fitted)

        models_out.append({
            "model": m_name,
            "fitted": _series(data.index, fitted),
            "forecast": _series(forecast_index, fc),
            "metrics": {"MAE": mae, "MAPE": mape, "RMSE": rmse, "R2": r2, "Remark": _remark(mape),
                        **_demand_metrics(actual, fitted)},
        })

        frame = pd.DataFrame(index=forecast_index)
        for col in label_columns:
            frame[col] = data[col].iloc[0]
        frame["Model"] = m_name
        frame["Forecast Qty"] = np.round(fc, 0)
        frame["MAE"], frame["MAPE"] = round(float(mae), 2), round(float(mape), 2)
        frame["RMSE"], frame["R²"] = round(float(rmse), 2), round(float(r2), 2)
        download_frames.append(frame)

    download_df = pd.concat(download_frames).reset_index().rename(columns={"index": "Date"})
    download_df["Date"] = download_df["Date"].dt.strftime("%d-%m-%Y")
    excel_buffer = io.BytesIO()
    download_df.to_excel(excel_buffer, index=False, engine='openpyxl')
    state["forecast_excel"] = excel_buffer.getvalue()

    # Save the run as a transaction (uploaded data x scenario) for the Dashboard
    models_out = _clean(models_out)
    scored = [m for m in models_out if m["metrics"]["MAPE"] is not None]
    best_model = min(scored, key=lambda m: m["metrics"]["MAPE"])["model"] if scored else None
    model_kpis = {m["model"]: _clean(_model_kpis(m, actual)) for m in models_out}
    if best_model:
        model_kpis[best_model]["IsBest"] = 1
    settings = {"time_freq": time_freq, "missing_method": state.get("missing_method"),
                "anomaly_strategy": state.get("anomaly_strategy"), "periods": req.periods}
    transaction_id = transactions_db.save_transaction(
        state["upload_id"], state.get("selection", {}), settings, req.models,
        _clean(_series(data.index, actual)), _clean(_data_kpis(actual)), models_out, best_model, model_kpis)

    return _clean({
        "transaction": transactions_db.get_transaction(transaction_id),
        "valueColumn": value_column,
        "actual": _series(data.index, actual),
        "models": models_out,
    })


# ---------------------------------------------------------------- tab 6: dashboard (stored transactions)

@app.get("/api/transactions")
def list_transactions():
    return _clean(transactions_db.list_transactions())


@app.get("/api/transactions/{transaction_id}/dashboard")
def transaction_dashboard(transaction_id: str):
    result = transactions_db.get_dashboard(transaction_id)
    if result is None:
        raise HTTPException(404, f"Transaction {transaction_id} not found.")
    return _clean(result)


@app.get("/api/forecast/download/{sid}")
def download_forecast(sid: str):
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
