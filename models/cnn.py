"""1-D CNN forecaster (one Conv1D layer + dense head).

Architecture search on the sample data (3 monthly series + 1 weekly; in-sample MAPE and 12-step hold-out MAPE):
the current Conv1D(64, kernel 2, relu) -> dropout 0.2 -> Dense(32, relu) scored best on the hold-out
(27.1% in-sample / 40.7% hold-out). More filters (128), kernel 3, a wider head (64), two conv layers, tanh,
no dropout, global-average pooling and Huber/higher-LR training were all worse on the hold-out.
Seed averaging and picking the seed with the best validation loss did not help either: with this little data the
result varies more between random initialisations than between architectures. The seed is therefore fixed
before the network is built, so a given dataset always gives the same (benchmarked) result.
"""
import numpy as np
import tensorflow as tf
from keras.layers import Conv1D, Dense, Dropout, Flatten, Input
from keras.models import Sequential

from models.deep_learning import _dl_fit, _dl_forecast, _dl_prepare, _dl_windows

_SEED = 42


def CNN_Model(step, end_date_obj, train_data2, sales_column, date_column):
    df2 = train_data2.copy().reset_index()
    scaled, padded, target_scaler, look_back = _dl_prepare(df2, sales_column)
    X_train, y_train = _dl_windows(scaled, look_back)   # (samples, time steps, features)

    # Seed weight initialisation too (previously only training was seeded, so every run differed)
    tf.keras.utils.set_random_seed(_SEED)
    model = Sequential([
        Input(shape=(look_back, X_train.shape[2])),
        Conv1D(filters=64, kernel_size=min(2, look_back), activation="relu"),
        Dropout(0.2),
        Flatten(),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam")
    model_fit = _dl_fit(model, X_train, y_train, epochs=500, batch_size=16)

    forecasted_value, fitted_data = _dl_forecast(model, scaled, padded, target_scaler, look_back, step)
    return np.round(forecasted_value, 3), model_fit, fitted_data
