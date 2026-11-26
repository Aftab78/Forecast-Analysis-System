"""LSTM forecaster (univariate, or multivariate when feature columns are given)."""
import numpy as np
import tensorflow as tf
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.layers import LSTM, Dense, Input
from keras.models import Sequential
from keras.optimizers import Adam

from models.deep_learning import _dl_forecast, _dl_prepare, _dl_windows

def LSTM_Model(step,end_date_obj,train_data2,sales_column,date_column,value_columns):
    df2 =train_data2.copy()
    df2 = df2.reset_index()
    # Multivariate when feature columns are selected: target + features are the inputs, target is the output
    scaled, padded, target_scaler, look_back = _dl_prepare(df2, sales_column, value_columns)
    X_train, y_train = _dl_windows(scaled, look_back)

    # One tanh LSTM layer. Benchmarked on the input/ datasets, the previous 3-layer 128/64/32 relu stack
    # overfit these short series and diverged on recursive forecasts (hold-out MAPE up to ~2000%).
    # relu inside LSTM cells is unbounded, so errors explode when predictions are fed back in; tanh
    # (the LSTM default) stays bounded. Deeper/wider stacks and dropout did not lower MAPE here.
    # Seed before building so weight initialisation (and therefore MAPE) is reproducible run to run
    tf.keras.utils.set_random_seed(42)
    model = Sequential()
    model.add(Input(shape=(look_back, X_train.shape[2])))
    model.add(LSTM(units=64, activation='tanh', recurrent_activation='sigmoid'))
    model.add(Dense(units=1))

    # Huber loss is less sensitive to demand spikes than MSE
    model.compile(loss='huber', optimizer=Adam(learning_rate=0.005), metrics=['mae'])

    n_val = int(len(X_train) * 0.15)
    monitor = 'val_loss' if n_val >= 2 else 'loss'
    callbacks = [ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=15, min_lr=1e-5),
                 EarlyStopping(monitor=monitor, patience=50, restore_best_weights=True)]
    if n_val >= 2:
        # Chronological hold-out: validate on the most recent windows
        model_fit = model.fit(X_train[:-n_val], y_train[:-n_val], validation_data=(X_train[-n_val:], y_train[-n_val:]),
                              epochs=1000, batch_size=8, shuffle=False, verbose=0, callbacks=callbacks)
    else:
        model_fit = model.fit(X_train, y_train, epochs=1000, batch_size=8, shuffle=False, verbose=0, callbacks=callbacks)

    forecasted_value, fitted_data = _dl_forecast(model, scaled, padded, target_scaler, look_back, step)
    return np.round(forecasted_value,3),model_fit,fitted_data
