"""ARIMA via Nixtla statsforecast AutoARIMA.

AutoARIMA (Hyndman-Khandakar algorithm, as in R's forecast::auto.arima) picks the differencing order with
unit-root tests (KPSS, plus a seasonal-strength test for D) and then searches (p, q) and seasonal (P, Q)
stepwise by AICc. On the sample data this beat the previous statsmodels grid search (18 fixed (p, d, q)
fits by AIC): lower in-sample MAPE (21.0% vs 25.1%) and back-test MAPE (37.9% vs 40.3%), ~100x faster.
"""
import numpy as np
from statsforecast.arima import arima_string
from statsforecast.models import AutoARIMA

from models import common  # noqa: F401  (warning filters)


def ARIMA_Model(step, orig_data, season_length=1):
    """
    Fit AutoARIMA on `orig_data` and forecast `step` periods ahead.

    season_length: periods per season (12 for monthly data, 7 for daily, 1 = non-seasonal). Seasonal
    terms are only searched when the history covers at least two full seasons.
    Returns (forecast, fitted values, model description such as "ARIMA(0,1,0)(1,1,0)[12]").
    """
    y = np.asarray(orig_data, dtype=float)
    if season_length > 1 and len(y) < 2 * season_length:
        season_length = 1

    model = AutoARIMA(season_length=season_length).fit(y)
    forecasted_value = model.predict(h=step)["mean"]
    fitted = model.predict_in_sample()["fitted"]
    if (y >= 0).all():   # demand cannot be negative
        forecasted_value, fitted = np.clip(forecasted_value, 0, None), np.clip(fitted, 0, None)

    description = arima_string(model.model_)
    print(f"AutoARIMA selected {description}; forecasted Value", np.round(forecasted_value, 3))
    return np.round(forecasted_value, 3), fitted, description
