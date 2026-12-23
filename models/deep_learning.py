"""Shared windowing / scaling / training helpers for the Keras models (RNN, CNN, LSTM)."""
import numpy as np
import tensorflow as tf
from keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler

from models import common  # noqa: F401  (warning filters)

# ********** Deep Learning Models (RNN / CNN / LSTM) ******************************
# The series is turned into a supervised problem: the previous `look_back` values predict the
# next value. Future values are forecast recursively, each prediction feeding the next window.

def _dl_look_back(n_rows):
    # Up to a year of monthly history, but leave enough windows to train on short series
    return max(1, min(12, n_rows // 4))

def _dl_windows(values, look_back):
    # values: (n_rows, n_features), target in column 0 -> X: (samples, look_back, n_features), y: (samples,)
    X, y = [], []
    for i in range(look_back, len(values)):
        X.append(values[i - look_back:i])
        y.append(values[i, 0])
    return np.array(X), np.array(y)

def _dl_prepare(df2, sales_column, value_columns=[]):
    columns = [sales_column] + list(value_columns)
    raw = df2[columns].astype(float).values
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(raw)
    target_scaler = MinMaxScaler().fit(raw[:, [0]])
    look_back = _dl_look_back(len(scaled))
    # Pad the start with the first row so every observation gets a one-step-ahead fitted value
    padded = np.vstack([np.repeat(scaled[:1], look_back, axis=0), scaled])
    return scaled, padded, target_scaler, look_back

def _dl_fit(model, X, y, epochs, batch_size):
    tf.random.set_seed(42)
    # Chronological hold-out: validate on the most recent windows, never on the training data itself
    n_val = int(len(X) * 0.15)
    if n_val >= 2:
        early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
        return model.fit(X[:-n_val], y[:-n_val], validation_data=(X[-n_val:], y[-n_val:]), epochs=epochs,
                         batch_size=batch_size, shuffle=False, verbose=0, callbacks=[early_stopping])
    early_stopping = EarlyStopping(monitor='loss', patience=20, restore_best_weights=True)
    return model.fit(X, y, epochs=epochs, batch_size=batch_size, shuffle=False, verbose=0, callbacks=[early_stopping])

def _dl_forecast(model, scaled, padded, target_scaler, look_back, step):
    # In-sample one-step-ahead predictions for every observation
    X_fit, _ = _dl_windows(padded, look_back)
    fitted_data = target_scaler.inverse_transform(model.predict(X_fit, verbose=0).reshape(-1, 1)).reshape(-1)

    # Recursive multi-step forecast; extra feature columns are held at their last observed value
    window = scaled[-look_back:].copy()
    forecasted_value = []
    for _ in range(step):
        next_value = model.predict(window[np.newaxis, :, :], verbose=0)[0, 0]
        forecasted_value.append(next_value)
        next_row = window[-1].copy()
        next_row[0] = next_value
        window = np.vstack([window[1:], next_row])
    forecasted_value = target_scaler.inverse_transform(np.array(forecasted_value).reshape(-1, 1)).reshape(-1)
    return forecasted_value, fitted_data
