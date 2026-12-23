"""Support Vector Regression on calendar features, hyper-parameters by grid search."""
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR

from models.common import calendar_frame, future_calendar

_PARAM_GRID = {
    "kernel": ["rbf"],
    "C": [0.1, 1, 10, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
    "gamma": [0.01, 0.1, 0.5, 1, "scale", "auto"],
    "epsilon": [0.001, 0.005, 0.01, 0.1, 0.5],
}


def SVR_Model(step, end_date_obj, train_data2, sales_column, date_column):
    train_data = calendar_frame(train_data2, date_column)
    X_train = train_data[["year", "month"]]
    orig_data = train_data[sales_column]

    grid_search = GridSearchCV(estimator=SVR(), param_grid=_PARAM_GRID, cv=5,
                               scoring="neg_mean_squared_error", n_jobs=-1, verbose=0)
    grid_search.fit(X_train, orig_data)
    model_fit = grid_search.best_estimator_.fit(X_train, orig_data)
    fitted_data = model_fit.predict(X_train)
    forecasted_value = model_fit.predict(future_calendar(end_date_obj, step))
    return np.round(forecasted_value, 3), model_fit, fitted_data
