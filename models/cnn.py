"""1-D CNN forecaster."""
import numpy as np
from keras.layers import Conv1D, Dense, Dropout, Flatten
from keras.models import Sequential

from models.deep_learning import _dl_fit, _dl_forecast, _dl_prepare, _dl_windows

def CNN_Model(step,end_date_obj,train_data2,sales_column,date_column):
    df2 = train_data2.copy()
    df2 = df2.reset_index()
    scaled, padded, target_scaler, look_back = _dl_prepare(df2, sales_column)
    # (samples, time steps, features)
    X_train, y_train = _dl_windows(scaled, look_back)

    model = Sequential()
    model.add(Conv1D(filters=64, kernel_size=min(2, look_back), activation='relu', input_shape=(look_back, X_train.shape[2])))
    model.add(Dropout(0.2))
    model.add(Flatten())
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1))

    model.compile(loss='mean_squared_error', optimizer='adam')
    model_fit = _dl_fit(model, X_train, y_train, epochs=500, batch_size=16)

    forecasted_value, fitted_data = _dl_forecast(model, scaled, padded, target_scaler, look_back, step)
    return np.round(forecasted_value, 3), model_fit, fitted_data
