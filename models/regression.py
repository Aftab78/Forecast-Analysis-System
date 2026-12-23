"""Regression on trend + seasonality: Linear Regression and Polynomial Regression.

Each date is described by its position in the series (the trend, scaled to 0..1 over the history) and, when the
data has a season (12 for monthly, 7 for daily), one indicator column per season position (month of year /
day of week). Future dates continue the trend and the seasonal cycle, so both models work for any frequency.

    LinearRegression_Model  straight-line trend + seasonal offsets (ordinary least squares)
    PolyRegression_Model    polynomial trend + seasonal offsets; the degree (2 or 3) is picked on a hold-out
                            of the latest dates, and a light ridge penalty keeps the curve from blowing up
                            when it is extrapolated
"""
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures

from models import common  # noqa: F401  (warning filters)

_POLY_DEGREES = (2, 3)
_POLY_ALPHA = 1e-3


def _design(positions, n_history, period, degree=1):
    """Feature matrix: polynomial terms of the scaled trend, then season indicators (first season dropped)."""
    positions = np.asarray(positions, dtype=float)
    trend = (positions / max(n_history - 1, 1)).reshape(-1, 1)
    columns = [PolynomialFeatures(degree, include_bias=False).fit_transform(trend)]
    if period > 1:
        season = positions.astype(int) % period
        columns.append(np.stack([(season == s).astype(float) for s in range(1, period)], axis=1))
    return np.hstack(columns)


def _fit_predict(estimator, y, period, degree, step):
    n = len(y)
    X = _design(np.arange(n), n, period, degree)
    model = estimator.fit(X, y)
    fitted = model.predict(X)
    forecast = model.predict(_design(np.arange(n, n + step), n, period, degree))
    return model, fitted, forecast


def _finish(forecast, fitted, y):
    if (y >= 0).all():   # demand data: no negative values
        forecast, fitted = np.clip(forecast, 0, None), np.clip(fitted, 0, None)
    return np.round(forecast, 3), fitted


def _season(y, period):
    """Seasonal indicators only when there are at least two full seasons to learn them from."""
    return period if len(y) >= 2 * period else 1


def LinearRegression_Model(step, train_data2, sales_column, period):
    y = train_data2[sales_column].astype(float).to_numpy()
    model, fitted, forecast = _fit_predict(LinearRegression(), y, _season(y, period), 1, step)
    forecast, fitted = _finish(forecast, fitted, y)
    return forecast, model, fitted


def _pick_degree(y, period):
    """Degree with the lowest error on the latest dates when trained on the earlier ones."""
    holdout = max(period, len(y) // 5)
    train, test = y[:-holdout], y[-holdout:]
    if len(train) < 2 * max(period, 4):
        return _POLY_DEGREES[0]
    errors = {}
    for degree in _POLY_DEGREES:
        _, _, pred = _fit_predict(Ridge(alpha=_POLY_ALPHA), train, _season(train, period), degree, holdout)
        errors[degree] = float(np.mean(np.abs(pred - test)))
    return min(errors, key=errors.get)


def PolyRegression_Model(step, train_data2, sales_column, period):
    y = train_data2[sales_column].astype(float).to_numpy()
    degree = _pick_degree(y, period)
    model, fitted, forecast = _fit_predict(Ridge(alpha=_POLY_ALPHA), y, _season(y, period), degree, step)
    forecast, fitted = _finish(forecast, fitted, y)
    return forecast, model, fitted, degree
