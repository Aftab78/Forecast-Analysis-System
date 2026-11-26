"""XGBoost regression on calendar features (year, month)."""
import numpy as np
from xgboost import XGBRegressor

from models.common import calendar_frame, first_output, future_calendar


def XGBR_Model(step, end_date_obj, train_data2, sales_column, date_column, value_columns):
    train_data = calendar_frame(train_data2, date_column)
    if len(value_columns) > 0:
        sales_column = [sales_column] + value_columns
    X_train = train_data[["year", "month"]]
    orig_data = train_data[sales_column]

    model = XGBRegressor(booster="gbtree", objective="reg:squarederror", max_depth=3, random_state=42, n_jobs=-1)
    model_fit = model.fit(X_train, orig_data)
    fitted_data = model_fit.predict(X_train)
    forecasted_value = model_fit.predict(future_calendar(end_date_obj, step))
    if len(value_columns) > 0:
        forecasted_value, fitted_data = first_output(forecasted_value), first_output(fitted_data)
    return np.round(forecasted_value, 3), model_fit, fitted_data
