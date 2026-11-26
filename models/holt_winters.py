"""Holt-Winters exponential smoothing (additive or multiplicative trend + season)."""
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from models import common  # noqa: F401  (warning filters)


def Holt_Winters_Model(step, orig_data, model_type, data_period):
    kind = "add" if model_type == "add" else "mul"
    mod = ExponentialSmoothing(orig_data, initialization_method="legacy-heuristic",
                               seasonal_periods=data_period, trend=kind, seasonal=kind)
    model_fit = mod.fit(optimized=True, use_brute=True)
    forecasted_value = model_fit.forecast(steps=step)
    return np.round(forecasted_value, 3), model_fit
