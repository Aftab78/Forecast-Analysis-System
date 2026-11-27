"""Forecasting models, one module per model.

    common.py          cal_mape and shared calendar-feature helpers
    arima.py           ARIMA_Model (Nixtla statsforecast AutoARIMA)
    sarima.py          SARIMA_Model, evaluate_sarima_order
    holt_winters.py    Holt_Winters_Model
    regression.py      LinearRegression_Model, PolyRegression_Model (trend + seasonality)
    random_forest.py   RFR_Model
    silverkite.py      SilverKite_Model (LinkedIn greykite, runs in .venv-greykite via silverkite_worker.py)
    svr.py             SVR_Model
    xgboost_model.py   XGBR_Model
    voting.py          Voting_Model
    deep_learning.py   shared Keras helpers for rnn / cnn / lstm
    rnn.py, cnn.py, lstm.py
    prophet_model.py   PROPHET_Model
    neural_forecast.py NHITS_Model, NBEATS_Model, MLP_Model, TCN_Model, StemGNN_Model, DeepAR_Model
                       (Nixtla neuralforecast)
    lag_llama_model.py Lagllama_Model, Lagllama_Model_Tuned
    foundation_models.py Chronos_Model, TimesFM_Model (pretrained transformer foundation models)

The FastAPI services that expose each model live in the `services` package.
Importing from `models` directly (e.g. `from models import ARIMA_Model`) keeps working.
"""
from models.common import cal_mape
from models.arima import ARIMA_Model
from models.sarima import SARIMA_Model, evaluate_sarima_order
from models.holt_winters import Holt_Winters_Model
from models.regression import LinearRegression_Model, PolyRegression_Model
from models.random_forest import RFR_Model
from models.silverkite import SilverKite_Model
from models.svr import SVR_Model
from models.xgboost_model import XGBR_Model
from models.voting import Voting_Model
from models.rnn import RNN_Model
from models.cnn import CNN_Model
from models.lstm import LSTM_Model
from models.prophet_model import PROPHET_Model
from models.neural_forecast import (DeepAR_Model, MLP_Model, NBEATS_Model, NHITS_Model, StemGNN_Model,
                                    TCN_Model)
from models.lag_llama_model import Lagllama_Model, Lagllama_Model_Tuned
from models.foundation_models import Chronos_Model, TimesFM_Model

__all__ = [
    "cal_mape", "ARIMA_Model", "SARIMA_Model", "evaluate_sarima_order",
    "Holt_Winters_Model", "LinearRegression_Model", "PolyRegression_Model", "RFR_Model", "SilverKite_Model", "SVR_Model", "XGBR_Model", "Voting_Model",
    "RNN_Model", "CNN_Model", "LSTM_Model", "PROPHET_Model",
    "NHITS_Model", "NBEATS_Model", "MLP_Model", "TCN_Model", "StemGNN_Model", "DeepAR_Model",
    "Lagllama_Model", "Lagllama_Model_Tuned", "Chronos_Model", "TimesFM_Model",
]
