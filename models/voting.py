"""Voting ensemble (Gradient Boosting + Random Forest + XGBoost) on calendar features."""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from models.common import calendar_frame, first_output, future_calendar


def Voting_Model(step, end_date_obj, train_data2, sales_column, date_column, value_columns):
    train_data = calendar_frame(train_data2, date_column)
    target_column = sales_column
    if len(value_columns) > 0:
        sales_column = [sales_column] + value_columns
    X_train = train_data[["year", "month"]]
    orig_data = train_data[sales_column]

    max_est = int(max(train_data[target_column]))
    n_estimators = max_est + int(max_est * 0.10)
    reg1 = GradientBoostingRegressor(n_estimators=n_estimators, learning_rate=0.1, max_depth=2, random_state=2,
                                     loss="squared_error")
    reg2 = RandomForestRegressor(random_state=24, n_jobs=-1)
    reg3 = XGBRegressor(booster="gbtree", objective="reg:squarederror", max_depth=2, n_estimators=n_estimators,
                        random_state=3, n_jobs=-1)
    model = VotingRegressor(estimators=[("gb", reg1), ("rf", reg2), ("xgb", reg3)])
    if len(value_columns) > 0:
        model = MultiOutputRegressor(model)

    model_fit = model.fit(X_train, orig_data)
    fitted_data = model_fit.predict(X_train)
    forecasted_value = model_fit.predict(future_calendar(end_date_obj, step))
    if len(value_columns) > 0:
        forecasted_value, fitted_data = first_output(forecasted_value), first_output(fitted_data)
    return np.round(forecasted_value, 3), model_fit, fitted_data
