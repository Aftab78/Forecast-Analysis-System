"""Prophet forecaster with back-test tuning and optional demand drivers."""
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from prophet import Prophet

from models.common import cal_mape

# ********** Prophet Model ******************************
#
# Accuracy-focused Prophet with optional demand drivers (internal: price, promo,
# marketing ... / external: weather, index, competitor ...):
#   * Hyper-parameters (trend flexibility, seasonality mode / strength, yearly
#     Fourier order) are chosen by rolling-origin back-tests on the history,
#     scored with the same MAPE as the rest of the app (cal_mape).
#   * Drivers are added as Prophet regressors. For each driver the best lag
#     (0..12) is chosen by correlation with the target. A lag >= forecast
#     horizon means its future values are already known; otherwise future
#     values come from `future_drivers` (planned values, e.g. a promo
#     calendar) or are forecast (seasonal-naive / recent mean).
#   * Drivers are only kept if the back-test shows they improve MAPE, so weak
#     or noisy drivers cannot make the forecast worse.
#   * Seasonality set from the data frequency (no daily/weekly terms for
#     monthly data, low Fourier order instead of 12), non-negative output for
#     non-negative series, fits run in parallel threads.


for _name in ("cmdstanpy", "prophet"):
    logging.getLogger(_name).disabled = True

_PROPHET_MIN_CORR = 0.3     # minimum |correlation| for a driver to be considered
_PROPHET_MAX_LAG = 12       # largest driver lag tried
_PROPHET_FOLDS = 6          # rolling-origin back-test windows (origins one period apart)
_PROPHET_MIN_GAIN = 0.10    # a tuned config must beat the default by >=10% ...
_PROPHET_MIN_WINS = 0.5     # ... and be better in at least half of the windows
_PROPHET_DRIVER_GAIN = 0.10 # drivers must cut back-test MAPE by >=10% ...
_PROPHET_DRIVER_WINS = 0.67 # ... and be better in at least 2/3 of the windows


def _prophet_period(time_freq):
    f = (time_freq or "").upper()
    if f.startswith(("M", "BM", "SM")):
        return 12
    if f.startswith("Q") or f.startswith("BQ"):
        return 4
    if f.startswith("W"):
        return 52
    if f.startswith(("D", "B")):
        return 7
    return 1


def _prophet_seasonality_kwargs(time_freq, n, yearly_order):
    """Prophet seasonality switches that match the data frequency."""
    f = (time_freq or "").upper()
    daily_like = f.startswith(("D", "B", "H", "T", "MIN", "S"))
    per_year = {12: 12, 4: 4, 52: 52, 7: 365}.get(_prophet_period(time_freq), 1)
    return {
        "yearly_seasonality": yearly_order if n >= 2 * per_year and per_year > 1 else False,
        "weekly_seasonality": daily_like and n >= 14,
        "daily_seasonality": f.startswith(("H", "T", "MIN", "S")),
    }


def _prophet_forecast_driver(history, steps, period):
    """Simple driver forecast: seasonal-naive if 2 seasons of history, else recent mean."""
    history = np.asarray(history, float)
    if period > 1 and len(history) >= 2 * period:
        return np.array([history[len(history) - period + (i % period)] for i in range(steps)])
    return np.full(steps, history[-min(len(history), max(period, 3)):].mean())


def _prophet_select_drivers(y, drivers):
    """Best lag per driver by |correlation|; keep drivers clearly above chance level."""
    selected = {}
    n = len(y)
    threshold = max(_PROPHET_MIN_CORR, 2.5 / np.sqrt(n))   # ~significance level for n points
    for col in drivers.columns:
        best_lag, best_corr = None, 0.0
        for lag in range(0, min(_PROPHET_MAX_LAG, n // 3) + 1):
            corr = y.corr(drivers[col].shift(lag))
            if pd.notna(corr) and abs(corr) > abs(best_corr) + 0.05:   # prefer smaller lags on near-ties
                best_lag, best_corr = lag, corr
        if best_lag is not None and abs(best_corr) >= threshold:
            selected[col] = best_lag
    return selected


def _prophet_design(ds, y, drivers, lags, step, time_freq, future_drivers=None):
    """Training frame and future frame (with lagged / forecast driver values)."""
    period = _prophet_period(time_freq)
    train = pd.DataFrame({"ds": ds.values, "y": y.values})
    future = pd.DataFrame({"ds": pd.date_range(ds.iloc[-1], periods=step + 1, freq=time_freq)[1:]})
    for col, lag in lags.items():
        hist = drivers[col].to_numpy(float)
        if future_drivers is not None and col in future_drivers:
            ahead = np.asarray(future_drivers[col], float)[:step]
            if len(ahead) < step:
                ahead = np.concatenate([ahead, _prophet_forecast_driver(hist, step - len(ahead), period)])
        else:
            ahead = _prophet_forecast_driver(hist, step, period)
        # clip spikes to the typical training range so one extreme value cannot dominate
        lo, hi = np.nanpercentile(hist, [2.5, 97.5])
        hist, ahead = np.clip(hist, lo, hi), np.clip(ahead, lo, hi)
        full = np.concatenate([hist, ahead])                     # driver over train + future
        shifted = pd.Series(full).shift(lag).bfill().to_numpy()  # value used at t = driver(t - lag)
        name = f"{col}_lag{lag}"
        train[name] = shifted[:len(hist)]
        future[name] = shifted[len(hist):]
    return train, future


def _prophet_fit_predict(train, future, cfg, time_freq, want_fitted=True):
    model = Prophet(
        growth="linear",
        changepoint_prior_scale=cfg["cps"],
        seasonality_prior_scale=cfg["sps"],
        seasonality_mode=cfg["mode"],
        changepoint_range=0.9,
        uncertainty_samples=0,   # only yhat is used -> much faster predict
        **_prophet_seasonality_kwargs(time_freq, len(train), cfg["order"]),
    )
    for col in train.columns:
        if col not in ("ds", "y"):
            model.add_regressor(col, prior_scale=cfg["sps"], standardize=True)
    model.fit(train)
    fitted = model.predict(train.drop(columns="y"))["yhat"].to_numpy() if want_fitted else None
    forecast = model.predict(future)["yhat"].to_numpy()
    return model, fitted, forecast


def _prophet_cv_score(ds, y, drivers, step, time_freq, cfg, origins):
    """Average hold-out MAPE over rolling origins (drivers re-forecast inside each fold)."""
    errors = []
    for o in origins:
        train, future = _prophet_design(ds.iloc[:o], y.iloc[:o],
                                        drivers.iloc[:o] if drivers is not None else None,
                                        cfg["lags"], step, time_freq)
        _, _, pred = _prophet_fit_predict(train, future, cfg, time_freq, want_fitted=False)
        errors.append(cal_mape(y.iloc[o:o + step].to_numpy(), pred, len(pred)))
    return np.asarray(errors, float)


def _prophet_scores(ds, y, drivers, step, time_freq, configs, origins):
    """Per-window back-test MAPE of every config, fitted in parallel threads."""
    def score(cfg):
        try:
            return _prophet_cv_score(ds, y, drivers, step, time_freq, cfg, origins)
        except Exception:
            return np.full(len(origins), np.inf)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        return list(pool.map(score, configs))


def _prophet_pick(configs, fold_scores, min_gain, min_wins):
    """configs[0] is the reference; another config wins only if it is clearly and
    consistently better (lower mean MAPE by `min_gain` and better in `min_wins` of windows)."""
    means = [float(np.mean(f)) for f in fold_scores]
    best = int(np.argmin(means))
    if best != 0:
        wins = float(np.mean(fold_scores[best] < fold_scores[0]))
        if means[best] < means[0] * (1 - min_gain) and wins >= min_wins:
            return configs[best], means[best]
    return configs[0], means[0]


def PROPHET_Model(step, end_date_obj, train_data2, sales_column, date_column, time_freq,
                  value_columns=None, future_drivers=None):
    """
    Prophet forecast. `value_columns` = demand-driver columns (optional),
    `future_drivers` = optional DataFrame/dict with planned future driver values
    (one row per forecast step). Returns (forecast, future_frame, fitted).
    """
    df2 = train_data2.copy().reset_index()
    ds = pd.to_datetime(df2[date_column]).reset_index(drop=True)
    y = df2[sales_column].astype(float).reset_index(drop=True)
    n = len(y)

    driver_cols = [c for c in (value_columns or []) if c in df2.columns and c != sales_column]
    drivers = (df2[driver_cols].apply(pd.to_numeric, errors="coerce").ffill().bfill().reset_index(drop=True)
               if driver_cols else None)
    positive = bool((y > 0).all())
    # reference = Prophet defaults close to the previous implementation
    base = {"cps": 0.05, "sps": 10.0, "mode": "additive", "order": 10, "lags": {}}
    min_train = max(12, 2 * step)
    origins = sorted(o for o in (n - step - k for k in range(_PROPHET_FOLDS)) if o >= min_train)

    # drivers + lags are chosen only on data before the first back-test window (no leakage)
    cut = origins[0] if origins else n
    driver_lags = (_prophet_select_drivers(y.iloc[:cut], drivers.iloc[:cut])
                   if drivers is not None and cut >= 24 else {})

    best, best_score = base, None
    if origins:
        # stage 1: trend flexibility, seasonality mode and yearly Fourier order (no drivers)
        stage1 = [base] + [dict(base, cps=c, mode=m, order=o)
                           for c in (0.01, 0.05, 0.2)
                           for m in (("additive", "multiplicative") if positive else ("additive",))
                           for o in (3, 6, 10)
                           if (c, m, o) != (base["cps"], base["mode"], base["order"])]
        best, best_score = _prophet_pick(stage1, _prophet_scores(ds, y, drivers, step, time_freq, stage1, origins),
                                         _PROPHET_MIN_GAIN, _PROPHET_MIN_WINS)
        # stage 2: drivers - none, each selected driver alone, all selected drivers
        if driver_lags:
            sets = [{}] + [{c: l} for c, l in driver_lags.items()] + ([driver_lags] if len(driver_lags) > 1 else [])
            stage2 = [dict(best, lags=l) for l in sets]
            best, best_score = _prophet_pick(stage2, _prophet_scores(ds, y, drivers, step, time_freq, stage2, origins),
                                             _PROPHET_DRIVER_GAIN, _PROPHET_DRIVER_WINS)

    train, future = _prophet_design(ds, y, drivers, best["lags"], step, time_freq, future_drivers)
    model, fitted, forecasted_value = _prophet_fit_predict(train, future, best, time_freq)
    if (y >= 0).all():
        fitted, forecasted_value = np.clip(fitted, 0, None), np.clip(forecasted_value, 0, None)

    used = ", ".join(f"{c} (lag {l})" for c, l in best["lags"].items()) or "none"
    print(f"PROPHET config: cps={best['cps']} mode={best['mode']} yearly_order={best['order']} "
          f"drivers={used} (candidates: {driver_lags or 'none'})"
          + (f"  back-test MAPE={best_score:.2f}" if best_score is not None else ""))
    print("PROPHET forecasted Value", np.round(forecasted_value, 3))
    return np.round(forecasted_value, 3), future, fitted
