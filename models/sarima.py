"""SARIMA: (p, d, q) x (P, D, Q, s) chosen by AIC grid search."""
import itertools

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from models import common  # noqa: F401  (warning filters)


def evaluate_sarima_order(data, time_freq):
    """Best order and seasonal order (all terms 0..1, season length `time_freq`) by AIC."""
    p = d = q = range(0, 2)
    pdq = list(itertools.product(p, d, q))
    seasonal_pdq = [(x[0], x[1], x[2], time_freq) for x in itertools.product(p, d, q)]

    best_aic, best_pdq, best_seasonal_pdq = np.inf, None, None
    for param in pdq:
        for param_seasonal in seasonal_pdq:
            results = SARIMAX(data, order=param, seasonal_order=param_seasonal,
                              enforce_invertibility=True, enforce_stationarity=False).fit(disp=False)
            if results.aic < best_aic:
                best_aic, best_pdq, best_seasonal_pdq = results.aic, param, param_seasonal
    print("Best ARIMA {} x {} model - AIC:{}".format(best_pdq, best_seasonal_pdq, best_aic))
    return best_pdq, best_seasonal_pdq


def SARIMA_Model(step, orig_data, best_pdq, best_seasonal_pdq):
    model_fit = SARIMAX(orig_data, order=best_pdq, seasonal_order=best_seasonal_pdq).fit(disp=False)
    forecasted_value = model_fit.forecast(steps=step)
    print("forecasted Value", forecasted_value)
    return np.round(forecasted_value, 3), model_fit
