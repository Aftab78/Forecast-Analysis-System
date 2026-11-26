"""Nixtla neuralforecast models: NHITS, NBEATS, MLP, TCN, StemGNN and DeepAR.

All are trained on the one demand series and forecast `step` periods directly (one network output per future
period, so predictions are not fed back recursively like the Keras RNN / CNN / LSTM).
NHITS, MLP, TCN and DeepAR also take feature columns as past (historical) exogenous inputs; NBEATS and StemGNN
are univariate. DeepAR is probabilistic (Student-t likelihood): its point forecast is the sample median.

Fitted values are one-step-ahead in-sample predictions: for every date, the prediction made from the latest
window that ends before it. The first observation has no history, so it keeps its actual value.

Hyperparameters: see _CONFIGS. The library defaults (e.g. 2 x 1024-unit MLP, 512-unit NHITS / NBEATS blocks,
1000 training steps) memorise these short series (in-sample MAPE < 1%) and forecast poorly, so smaller networks
and fewer steps were chosen by a hold-out benchmark on the sample data.
"""
import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from models import common  # noqa: F401  (warning filters)

warnings.filterwarnings("ignore", module="lightning")
warnings.filterwarnings("ignore", module="pytorch_lightning")
warnings.filterwarnings("ignore", module="neuralforecast")
for _name in ("lightning", "lightning.pytorch", "lightning_fabric", "pytorch_lightning", "neuralforecast"):
    logging.getLogger(_name).setLevel(logging.ERROR)

from neuralforecast import NeuralForecast  # noqa: E402
from neuralforecast.losses.pytorch import MAE, DistributionLoss  # noqa: E402
from neuralforecast.models import MLP, NBEATS, NHITS, TCN, DeepAR, StemGNN  # noqa: E402

_SEED = 42

# Quiet, file-free Lightning training on CPU (no logs / checkpoints written to the project folder).
# start_padding_enabled lets short series train on windows that reach back before the first observation.
_TRAINER = dict(accelerator="cpu", enable_progress_bar=False, enable_model_summary=False, logger=False,
                enable_checkpointing=False, start_padding_enabled=True, random_seed=_SEED)


@dataclass(frozen=True)
class _Config:
    cls: type
    params: dict = field(default_factory=dict)
    max_input_size: int = 12     # look-back window, capped at half the series
    min_horizon: int = 1         # NBEATS trend / seasonality stacks need h >= 2
    column: str = ""             # prediction column (default: model name)
    multi_series: bool = False   # StemGNN: no predict_insample, needs n_series


_U128 = [[128, 128]] * 3

_CONFIGS = {
    # hold-out 48.6% vs 74.2% for the default 512-unit blocks / 12-period window / 300 steps
    "NHITS": _Config(NHITS, dict(max_steps=200, scaler_type="robust", mlp_units=_U128), max_input_size=24),
    # hold-out 53.7% vs 76.7% for the default 512-unit blocks / 12-period window / 300 steps
    "NBEATS": _Config(NBEATS, dict(max_steps=200, scaler_type="robust", mlp_units=_U128),
                      max_input_size=24, min_horizon=2),
    # hold-out 41.3% vs 75.0% for the default 2 x 1024 units
    "MLP": _Config(MLP, dict(max_steps=300, scaler_type="robust", hidden_size=128)),
    # hold-out 60.0% vs 245.5% for the default (128 units, kernel 2, dilations up to 16 blew up on weekly data)
    "TCN": _Config(TCN, dict(max_steps=300, scaler_type="robust", encoder_hidden_size=64, decoder_hidden_size=64,
                             kernel_size=3, dilations=[1, 2, 4])),
    # hold-out 43.6% vs 47.3% with robust scaling / dropout 0.5
    "StemGNN": _Config(StemGNN, dict(max_steps=300, scaler_type="standard", dropout_rate=0.3, n_series=1),
                       multi_series=True),
    # without scaling the Student-t head cannot reach demand in the thousands (flat ~20 forecasts);
    # hold-out 40.1% vs 109.0% with robust scaling and a 12-period window (blew up to 300% on weekly data)
    "DeepAR": _Config(DeepAR, dict(max_steps=300, scaler_type="standard", trajectory_samples=100,
                                   loss=DistributionLoss("StudentT", level=[80]), valid_loss=MAE()),
                      max_input_size=24, column="DeepAR-median"),
}


def _input_size(cfg, n_rows):
    return max(4, min(cfg.max_input_size, n_rows // 2))


def _one_step_fitted(nf, cfg, df, col):
    """One-step-ahead in-sample prediction for every row (row 0 = actual)."""
    y = df["y"].to_numpy(dtype=float)
    if cfg.multi_series:
        # multivariate models have no predict_insample: predict from each history prefix (no retraining)
        fitted = [y[0]] + [float(nf.predict(df=df.iloc[:i])[col].iloc[0]) for i in range(1, len(df))]
        return np.asarray(fitted, dtype=float)
    insample = nf.predict_insample(step_size=1)
    insample = insample[insample["ds"] > insample["cutoff"]]
    one_step = insample.sort_values(["ds", "cutoff"]).groupby("ds")[col].last()   # latest window before each date
    fitted = one_step.reindex(df["ds"]).to_numpy(dtype=float)
    fitted[0] = y[0]
    return np.where(np.isfinite(fitted), fitted, y)


def _nf_run(name, step, train_data2, sales_column, time_freq, features=()):
    """Train model `name` on the history and return (forecast[step], one-step fitted values[n])."""
    cfg = _CONFIGS[name]
    features = list(features or [])
    data = train_data2[[sales_column] + features].astype(float)
    y = data[sales_column].to_numpy()
    df = pd.DataFrame({"unique_id": "series", "ds": pd.DatetimeIndex(data.index), "y": y})
    for f in features:
        df[f] = data[f].to_numpy()

    exog = {"hist_exog_list": features} if features else {}
    model = cfg.cls(h=max(step, cfg.min_horizon), input_size=_input_size(cfg, len(df)),
                    **cfg.params, **exog, **_TRAINER)
    nf = NeuralForecast(models=[model], freq=time_freq)
    nf.fit(df)
    col = cfg.column or cfg.cls.__name__

    forecast = nf.predict()[col].to_numpy(dtype=float)[:step]
    fitted = _one_step_fitted(nf, cfg, df, col)

    if (y >= 0).all():   # demand data: no negative forecasts
        forecast, fitted = np.clip(forecast, 0, None), np.clip(fitted, 0, None)
    return np.round(forecast, 3), fitted


def NHITS_Model(step, train_data2, sales_column, time_freq, features=()):
    return _nf_run("NHITS", step, train_data2, sales_column, time_freq, features)


def NBEATS_Model(step, train_data2, sales_column, time_freq):
    return _nf_run("NBEATS", step, train_data2, sales_column, time_freq)


def MLP_Model(step, train_data2, sales_column, time_freq, features=()):
    return _nf_run("MLP", step, train_data2, sales_column, time_freq, features)


def TCN_Model(step, train_data2, sales_column, time_freq, features=()):
    return _nf_run("TCN", step, train_data2, sales_column, time_freq, features)


def StemGNN_Model(step, train_data2, sales_column, time_freq):
    return _nf_run("StemGNN", step, train_data2, sales_column, time_freq)


def DeepAR_Model(step, train_data2, sales_column, time_freq, features=()):
    return _nf_run("DeepAR", step, train_data2, sales_column, time_freq, features)
