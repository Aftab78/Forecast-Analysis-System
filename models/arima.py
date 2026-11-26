"""ARIMA: (p, d, q) chosen by AIC grid search."""
import itertools

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from models import common  # noqa: F401  (warning filters)


def evaluate_arima_order(data):
    """Best (p, d, q) with p, q in 1..3 and d in 1..2, by AIC."""
    pdq = list(itertools.product(range(1, 4), range(1, 3), range(1, 4)))
    best_aic, best_pdq = np.inf, None
    for param in pdq:
        results = ARIMA(data, order=param).fit()
        if results.aic < best_aic:
            best_aic, best_pdq = results.aic, param
    print("Best ARIMA {} model - AIC:{}".format(best_pdq, best_aic))
    return best_pdq


def ARIMA_Model(step, orig_data, best_pdq):
    mod = ARIMA(orig_data, order=best_pdq, enforce_stationarity=False, enforce_invertibility=False)
    model_fit = mod.fit()
    forecasted_value = model_fit.forecast(steps=step)
    print("forecasted Value", forecasted_value)
    return np.round(forecasted_value, 3), model_fit
