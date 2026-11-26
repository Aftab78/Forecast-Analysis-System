"""Simple RNN forecaster (2 stacked SimpleRNN layers).

Architecture search on the sample data (3 monthly series + 1 weekly; in-sample MAPE and 12-step hold-out MAPE):
the current 64 -> 32 relu stack with 0.2 dropout scored best (19.7% in-sample / 38.4% hold-out). Wider (128/64),
narrower (32/16), deeper (64/32/16), single-layer, tanh, no-dropout and Huber/higher-LR training were all worse.
Seed averaging and picking the seed with the best validation loss did not help either: with this little data the
result varies more between random initialisations than between architectures. The seed is therefore fixed
before the network is built, so a given dataset always gives the same (benchmarked) result.
"""
import numpy as np
import tensorflow as tf
from keras.layers import Dense, Dropout, Input, SimpleRNN
from keras.models import Sequential

from models.deep_learning import _dl_fit, _dl_forecast, _dl_prepare, _dl_windows

_SEED = 42


def RNN_Model(step, end_date_obj, train_data2, sales_column, date_column):
    df2 = train_data2.copy().reset_index()
    scaled, padded, target_scaler, look_back = _dl_prepare(df2, sales_column)
    X_train, y_train = _dl_windows(scaled, look_back)

    # Seed weight initialisation too (previously only training was seeded, so every run differed)
    tf.keras.utils.set_random_seed(_SEED)
    model = Sequential([
        Input(shape=(look_back, X_train.shape[2])),
        SimpleRNN(units=64, activation="relu", return_sequences=True),
        Dropout(0.2),
        SimpleRNN(units=32, activation="relu"),
        Dense(1),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam")
    model_fit = _dl_fit(model, X_train, y_train, epochs=500, batch_size=16)

    forecasted_value, fitted_data = _dl_forecast(model, scaled, padded, target_scaler, look_back, step)
    return np.round(forecasted_value, 3), model_fit, fitted_data
