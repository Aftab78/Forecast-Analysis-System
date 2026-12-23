"""Async orchestration: run models concurrently (full history + optional train/test split) and score them.

Used by /api/forecast (several models, session data) and by each per-model service (one model, inline data),
so both report identical metrics.
"""
import asyncio
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from models.common import cal_mape
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelSpec, as_array, run_model
from services.common import (MIN_TRAIN_ROWS, TEST_SIZE_MAX, TEST_SIZE_MIN, clean, demand_metrics, remark, series,
                             test_rows)
from services.progress import ForecastProgress


class ForecastInputError(ValueError):
    """Invalid request (bad split size, too little data, ...) -> HTTP 400."""


class ModelExecutionError(RuntimeError):
    """A model failed on the full history -> HTTP 500."""

    def __init__(self, model: str, error: BaseException):
        super().__init__(f"{model}: {error}")
        self.model, self.error = model, error


@dataclass
class ScoredModel:
    output: ModelOutput
    record: Dict          # JSON-ready model entry: model, fitted, forecast, test, metrics
    forecast: np.ndarray
    split_metrics: Dict


@dataclass
class ForecastResult:
    models: List[ScoredModel]
    split: Optional[Dict]
    rank_key: str          # "TestMAPE" when a split was evaluated, else "MAPE"
    forecast_index: pd.DatetimeIndex
    n_test: int


def _check_split(n_rows: int, test_size: float) -> int:
    n_test = test_rows(n_rows, test_size)
    if test_size and not (TEST_SIZE_MIN <= test_size <= TEST_SIZE_MAX):
        raise ForecastInputError(f"Test size must be between {TEST_SIZE_MIN}% and {TEST_SIZE_MAX}%.")
    if n_test and n_rows - n_test < MIN_TRAIN_ROWS:
        raise ForecastInputError(f"Not enough data for a train/test split: {n_rows} periods leave fewer than "
                                 f"{MIN_TRAIN_ROWS} for training. Use a smaller test size or turn the split off.")
    return n_test


def _split_metrics(test_out: ModelOutput, train_actual, test_actual, n_test):
    test_fc = as_array(test_out.forecast)[:n_test]
    train_fitted = as_array(test_out.fitted)
    ok = np.isfinite(test_fc) & np.isfinite(test_actual[:len(test_fc)])
    ta, tf_ = test_actual[:len(test_fc)][ok], test_fc[ok]
    metrics = {
        "TrainMAPE": cal_mape(list(train_actual), list(train_fitted), len(train_fitted)),
        "TestMAPE": cal_mape(list(ta), list(tf_), len(ta)) if len(ta) else None,
        "TestMAE": mean_absolute_error(ta, tf_) if len(ta) else None,
        "TestRMSE": np.sqrt(mean_squared_error(ta, tf_)) if len(ta) else None,
    }
    return metrics, test_fc


def runs_per_model(n_rows: int, test_size: float) -> int:
    """1 run on the full history, plus 1 on the training part when a train/test split is requested."""
    return 2 if test_rows(n_rows, test_size) else 1


async def run_forecast(specs: List[ModelSpec], inp: ModelInput, periods: int, test_size: float = 0,
                       progress: Optional[ForecastProgress] = None) -> ForecastResult:
    """Run every model on the full history and, with a split, on the training part - all concurrently.
    Each model is scored as soon as its own runs finish and reported to `progress` (if given)."""
    if not specs:
        raise ForecastInputError("Select at least one model.")
    if not inp.time_freq:
        raise ForecastInputError("Could not infer the time frequency of the data, so forecast dates cannot be built.")
    n = len(inp.data)
    n_test = _check_split(n, test_size)
    train_inp = inp.head(n - n_test) if n_test else None

    actual = inp.y
    forecast_index = pd.date_range(start=inp.data.index[-1] + pd.DateOffset(1), periods=periods, freq=inp.time_freq)
    split_data = None
    if n_test:
        split_data = (actual.iloc[:-n_test].to_numpy(dtype=float), actual.iloc[-n_test:].to_numpy(dtype=float),
                      inp.data.index[-n_test:])

    async def tracked_run(spec, model_inp, horizon):
        try:
            return await run_model(spec, model_inp, horizon,
                                   on_start=(lambda: progress.run_started(spec.key)) if progress else None)
        finally:
            if progress:
                progress.run_finished(spec.key)

    async def one_model(spec):
        jobs = [tracked_run(spec, inp, periods)] + ([tracked_run(spec, train_inp, n_test)] if n_test else [])
        results = await asyncio.gather(*jobs, return_exceptions=True)
        out, test_out = results[0], (results[1] if n_test else None)
        if isinstance(out, BaseException):
            if progress:
                progress.model_done(spec.key, error=str(out))
            raise ModelExecutionError(spec.key, out)
        scored = _score(out, test_out, inp, forecast_index, n_test, split_data)
        if progress:
            progress.model_done(spec.key, record=scored.record)
        return scored, (str(test_out) if isinstance(test_out, BaseException) else None)

    outcomes = await asyncio.gather(*(one_model(s) for s in specs), return_exceptions=True)
    for o in outcomes:
        if isinstance(o, BaseException):
            raise o
    scored = [s for s, _ in outcomes]
    test_errors = {spec.key: err for spec, (_, err) in zip(specs, outcomes) if err is not None}

    rank_key = "TestMAPE" if any(m.record["metrics"].get("TestMAPE") is not None for m in scored) else "MAPE"
    split = None
    if n_test:
        split = clean({"testSize": test_size, "trainRows": n - n_test, "testRows": n_test,
                       "testStart": inp.data.index[-n_test], "rankedBy": rank_key, "errors": test_errors})
    return ForecastResult(scored, split, rank_key, forecast_index, n_test)


def _score(out: ModelOutput, test_out, inp: ModelInput, forecast_index, n_test: int, split_data) -> ScoredModel:
    """Metrics of one model: in-sample on the full history, plus Train / Test MAPE with a split."""
    actual = inp.y
    fc, fitted = as_array(out.forecast), as_array(out.fitted)
    if out.own_metrics is not None:
        mae, mape, rmse = out.own_metrics
        r2 = 1 - (mape / 100)
    else:
        mae = mean_absolute_error(actual, fitted)
        mape = cal_mape(actual, fitted, len(fitted))
        rmse = np.sqrt(mean_squared_error(actual, fitted))
        r2 = r2_score(actual, fitted)

    split_metrics, test_series = {}, None
    if test_out is not None and not isinstance(test_out, BaseException):
        train_actual, test_actual, test_index = split_data
        split_metrics, test_fc = _split_metrics(test_out, train_actual, test_actual, n_test)
        test_series = series(test_index[:len(test_fc)], test_fc)

    record = {
        "model": out.name,
        "fitted": series(inp.data.index, fitted),
        "forecast": series(forecast_index, fc),
        "test": test_series,
        "notes": out.notes,
        "metrics": {"MAE": mae, "MAPE": mape, "RMSE": rmse, "R2": r2, "Remark": remark(mape),
                    **demand_metrics(actual, fitted), **split_metrics},
    }
    return ScoredModel(out, clean(record), fc, split_metrics)


# ---------------------------------------------------------------- per-model service endpoint

def input_from_request(spec: ModelSpec, req: ModelServiceRequest) -> ModelInput:
    """Validate the inline history of a service request and turn it into a ModelInput."""
    df = pd.DataFrame(req.data)
    for col in ("date", "value"):
        if col not in df.columns:
            raise ForecastInputError(f'Every row of `data` needs a "{col}" field.')
    if req.features and not spec.multivariate:
        raise ForecastInputError(f"{spec.key} is univariate; remove `features` or use a multivariate model.")
    missing = [f for f in req.features if f not in df.columns]
    if missing:
        raise ForecastInputError(f"Feature columns not found in `data`: {', '.join(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        raise ForecastInputError("Some `date` values could not be parsed.")
    cols = ["value"] + list(req.features)
    try:
        df[cols] = df[cols].astype(float)
    except (TypeError, ValueError):
        raise ForecastInputError("`value` and feature columns must be numeric.")
    if df[cols].isna().any().any():
        raise ForecastInputError("`data` has missing values; fill them first (see /api/missing).")

    df = df.set_index("date").sort_index()[cols]
    time_freq = req.timeFreq or pd.infer_freq(df.index)
    return ModelInput(df, "value", "date", list(req.features), time_freq)


async def serve(spec: ModelSpec, req: ModelServiceRequest) -> Dict:
    """Body of every POST /api/models/{slug} endpoint."""
    try:
        inp = input_from_request(spec, req)
        result = await run_forecast([spec], inp, req.periods, req.testSize)
    except ForecastInputError as e:
        raise HTTPException(400, str(e))
    except ModelExecutionError as e:
        raise HTTPException(500, f"Model execution failed: {e}")
    return {**result.models[0].record, "split": result.split}
