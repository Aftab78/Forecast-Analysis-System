import warnings
warnings.filterwarnings(action='ignore', category=FutureWarning) # setting ignore as a parameter and further adding category
warnings.simplefilter('ignore')
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.simplefilter('ignore', ConvergenceWarning)

import numpy as np
import pandas as pd
from numpy import array
import math
from copy import deepcopy
import matplotlib.pyplot as plt

from datetime import datetime
from dateutil.relativedelta import relativedelta
import contextlib
import itertools
import os
from itertools import islice

import matplotlib.dates as mdates


from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import RandomForestRegressor , GradientBoostingRegressor, VotingRegressor
from xgboost import XGBRegressor
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV

from keras.models import Sequential
from keras.layers import LSTM, Dense ,BatchNormalization,Dropout,SimpleRNN,LeakyReLU,Flatten
from keras.layers import Conv1D
from keras.layers import MaxPooling1D
import tensorflow as tf

from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.python.keras.utils.generic_utils import get_custom_objects
from keras import backend as K
from keras.layers import Activation
def custom_activation(x, beta = 0.5):
        return (K.sigmoid(beta * x) * x)

get_custom_objects().update({'custom_activation': Activation(custom_activation)})

from prophet import Prophet
import torch
from gluonts.torch.distributions.studentT import StudentTOutput
from gluonts.dataset.pandas import PandasDataset
from gluonts.dataset.repository.datasets import get_dataset
from gluonts.evaluation import Evaluator, make_evaluation_predictions

from lag_llama.gluon.gluonts_compat import NegativeLogLikelihood

# Add the classes pickled in lag-llama.ckpt to safe globals (needed for torch.load weights_only=True)
torch.serialization.add_safe_globals([NegativeLogLikelihood, StudentTOutput])

from lag_llama.gluon.estimator import LagLlamaEstimator

def cal_mape(actual_data, fit_data, term):
    #term  = 12
    lastActualData = actual_data[-term:]
    lastFitData    = fit_data[-term:]        
    i = 0
    count = 0
    ape = 0
    for actualVal in lastActualData:
        if(actualVal != 0):
            val = (abs(actualVal - lastFitData[i])/actualVal)*100
            #print(val)
            if(val <100):
                count = count + 1
                ape  = ape + val       
        i = i+1
        
    if(count!=0):
        mape_cal = (ape/count)
    else:
        mape_cal=99
            
    if(math.isnan(mape_cal)):        
            return 0
    else:      
        return mape_cal
    
def evaluate_arima_order (data):
    # Define the p, d and q parameters to take any value between 0 and 2
    p = range(1,4)
    d = range(1,3)
    q = range(1,4)
        
    # Generate all different combinations of p, d and q triplets
    pdq = list(itertools.product(p, d, q))
    #print(pdq)
        
    best_aic = np.inf
    best_pdq = None
    temp_model = None
    for param in pdq:   
        temp_model = ARIMA(data,order=param)
        results = temp_model.fit()
        if results.aic < best_aic:
            best_aic = results.aic
            best_pdq = param 
    print("Best ARIMA {} model - AIC:{}".format(best_pdq,best_aic))  
      
    return best_pdq

def ARIMA_Model(step,orig_data,best_pdq):      
        
    mod = ARIMA(orig_data, order=best_pdq,enforce_stationarity=False, enforce_invertibility=False)
    model_fit = mod.fit()  
        
    forecasted_value = model_fit.forecast(steps = step)        
    print("forecasted Value",forecasted_value)
    
    return np.round(forecasted_value,3),model_fit

def evaluate_sarima_order (data,time_freq):
    # Define the p, d and q parameters to take any value between 0 and 2
    p = d = q = range(0, 2)
    # Generate all different combinations of p, d and q triplets
    pdq = list(itertools.product(p, d, q))        
    # Generate all different combinations of seasonal p, q and q triplets
    seasonal_pdq = [(x[0], x[1], x[2], time_freq) for x in list(itertools.product(p, d, q))]
        
    best_aic = np.inf
    best_pdq = None
    best_seasonal_pdq = None
    temp_model = None
    for param in pdq:   
        for param_seasonal in seasonal_pdq: 
            temp_model = SARIMAX(data,order=param,seasonal_order = param_seasonal,enforce_invertibility=True,enforce_stationarity=False)
            results = temp_model.fit(disp=False)
            if results.aic < best_aic:
                best_aic = results.aic
                best_pdq = param
                best_seasonal_pdq = param_seasonal
    print("Best ARIMA {} x {} model - AIC:{}".format(best_pdq,best_seasonal_pdq,best_aic)) 
    
    return  best_pdq,best_seasonal_pdq
def SARIMA_Model(step,orig_data,best_pdq,best_seasonal_pdq):        
        
    mod = SARIMAX(orig_data,order=best_pdq,seasonal_order=best_seasonal_pdq)
    model_fit = mod.fit(disp=False)     
        
    forecasted_value = model_fit.forecast(steps = step)        
    print("forecasted Value",forecasted_value)

    return np.round(forecasted_value,3),model_fit

def Holt_Winters_Model(step,orig_data,model_type,data_period):  
    #print("In holtz winter")      
    if(model_type=='add'):
        mod = ExponentialSmoothing(orig_data , initialization_method= 'legacy-heuristic',seasonal_periods=data_period,trend='add', seasonal='add')
    else:
        mod = ExponentialSmoothing(orig_data ,initialization_method= 'legacy-heuristic',seasonal_periods=data_period ,trend='mul',seasonal='mul')
        
    model_fit = mod.fit(optimized=True,use_brute=True)  
    #print(model_fit.summary())
    
    forecasted_value = model_fit.forecast(steps = step)
    #print("forecasted Value",forecasted_value)       
 
    return np.round(forecasted_value,3),model_fit
# ********** Random Forest Regression Model (RFR Model)
def RFR_Model(step,end_date_obj,train_data2,sales_column,date_column,value_columns):
    train_data =train_data2.copy()
    train_data = train_data.reset_index()
    train_data['year'] = train_data[date_column].dt.year
    train_data['month'] = train_data[date_column].dt.month
    #train_data['day'] = train_data[date_column].dt.day   
    if(len(value_columns)>0):
        sales_column = [sales_column]+value_columns
    X_train = train_data[['year', 'month']]
    orig_data = train_data[sales_column] 
    
    model = RandomForestRegressor(random_state= 42,n_jobs=-1)

    model_fit = model.fit(X_train,orig_data)
    fitted_data = model_fit.predict(X_train)
    
    fdateList=[]
    for i in range(1,step+1):
        date_after_month = end_date_obj+ relativedelta(months=i) 
        fdateList.append(date_after_month.strftime("%d-%m-%Y"))            
    forecast_date=pd.DataFrame(fdateList,columns=[date_column])
        
    forecast_date['year'] = forecast_date[date_column].apply(lambda x: int(x[-4:]))
    forecast_date['month'] = forecast_date[date_column].apply(lambda x: int(x[3:5]))
    X_test=forecast_date[['year', 'month']]    
    forecasted_value = model_fit.predict(X_test)
    temp=[]
    fitt_temp=[]
    if(len(value_columns)>0):
        for x in forecasted_value:
            temp.append(x[0])
        forecasted_value=temp
        for x in fitted_data:            
            fitt_temp.append(x[0])
            fitted_data=fitt_temp
    print(" RFR_Model forecasted Value",forecasted_value)       
    return np.round(forecasted_value,3),model_fit,fitted_data
    
# ********** Random Forest Regression Model (RFR Model)
def SVR_Model(step,end_date_obj,train_data2,sales_column,date_column):
    train_data =train_data2.copy()
    train_data = train_data.reset_index()
    train_data['year'] = train_data[date_column].dt.year
    train_data['month'] = train_data[date_column].dt.month
    #train_data['day'] = train_data[date_column].dt.day   
    
    X_train = train_data[['year', 'month']]
    orig_data = train_data[sales_column] 
    
    # Define the parameter grid for hyper-parameter tuning
    param_grid = {
        'kernel': ['rbf'],
        'C': [0.1, 1, 10, 100, 200,300,400,500,600,700,800,900,1000],
        'gamma': [0.01, 0.1, 0.5, 1, 'scale', 'auto'],
        'epsilon': [0.001, 0.005, 0.01, 0.1, 0.5]
    }
    # Initialize SVR model
    svr = SVR()
    grid_search = GridSearchCV(estimator=svr, param_grid=param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1, verbose=0)
    # Fit the grid search to the data
    grid_search.fit(X_train, orig_data)
    model = grid_search.best_estimator_

    model_fit = model.fit(X_train,orig_data)
    fitted_data = model_fit.predict(X_train)
    
    fdateList=[]
    for i in range(1,step+1):
        date_after_month = end_date_obj+ relativedelta(months=i) 
        fdateList.append(date_after_month.strftime("%d-%m-%Y"))            
    forecast_date=pd.DataFrame(fdateList,columns=[date_column])
        
    forecast_date['year'] = forecast_date[date_column].apply(lambda x: int(x[-4:]))
    forecast_date['month'] = forecast_date[date_column].apply(lambda x: int(x[3:5]))
    X_test=forecast_date[['year', 'month']]    
    forecasted_value = model_fit.predict(X_test)
    
    return np.round(forecasted_value,3),model_fit,fitted_data
    
# ********** Random Forest Regression Model (RFR Model)
def XGBR_Model(step,end_date_obj,train_data2,sales_column,date_column,value_columns):
    train_data =train_data2.copy()
    train_data = train_data.reset_index()
    train_data['year'] = train_data[date_column].dt.year
    train_data['month'] = train_data[date_column].dt.month
    #train_data['day'] = train_data[date_column].dt.day   
    if(len(value_columns)>0):
        sales_column = [sales_column]+value_columns
    X_train = train_data[['year', 'month']]
    orig_data = train_data[sales_column] 
    
    #max_est=int(max(orig_data))
    #model = XGBRegressor(booster='gbtree', objective='reg:squarederror', max_depth=2,n_estimators=(max_est+int(max_est*0.10)), random_state=3, n_jobs=-1) 
    
    model = XGBRegressor(booster='gbtree', objective='reg:squarederror', max_depth=3,random_state= 42,n_jobs=-1)

    model_fit = model.fit(X_train,orig_data)
    fitted_data = model_fit.predict(X_train)
    
    fdateList=[]
    for i in range(1,step+1):
        date_after_month = end_date_obj+ relativedelta(months=i) 
        fdateList.append(date_after_month.strftime("%d-%m-%Y"))            
    forecast_date=pd.DataFrame(fdateList,columns=[date_column])
        
    forecast_date['year'] = forecast_date[date_column].apply(lambda x: int(x[-4:]))
    forecast_date['month'] = forecast_date[date_column].apply(lambda x: int(x[3:5]))
    X_test=forecast_date[['year', 'month']]    
    forecasted_value = model_fit.predict(X_test)
    temp=[]
    fitt_temp=[]
    if(len(value_columns)>0):
        for x in forecasted_value:
            temp.append(x[0])
        forecasted_value=temp
        for x in fitted_data:            
            fitt_temp.append(x[0])
            fitted_data=fitt_temp
    return np.round(forecasted_value,3),model_fit,fitted_data
# ********** Voting Regression Model (Voting Model)
def Voting_Model(step,end_date_obj,train_data2,sales_column,date_column,value_columns):
    from sklearn.multioutput import MultiOutputRegressor

    train_data =train_data2.copy()
    train_data = train_data.reset_index()
    train_data['year'] = train_data[date_column].dt.year
    train_data['month'] = train_data[date_column].dt.month
    #train_data['day'] = train_data[date_column].dt.day   
    sales_column2=deepcopy(sales_column)
    if(len(value_columns)>0):
        sales_column = [sales_column]+value_columns
    X_train = train_data[['year', 'month']]
    orig_data = train_data[sales_column] 
    orig_data2 = train_data[sales_column2] 
    
    max_est=int(max(orig_data2))  
        
    reg1 = GradientBoostingRegressor(n_estimators=(max_est+int(max_est*0.10)), learning_rate=0.1, max_depth=2, random_state=2,loss='squared_error')
    reg2 = RandomForestRegressor(random_state= 24,n_jobs=-1)
    reg3 = XGBRegressor(booster='gbtree', objective='reg:squarederror', max_depth=2,n_estimators=(max_est+int(max_est*0.10)), random_state=3, n_jobs=-1)        
    model = VotingRegressor(estimators=[('gb', reg1), ('rf', reg2),('xgb', reg3)])
    
    if(len(value_columns)>0):
        model = MultiOutputRegressor(model)
    
    model_fit = model.fit(X_train,orig_data)
    fitted_data = model_fit.predict(X_train)
    # Predict multiple outputs

    fdateList=[]
    for i in range(1,step+1):
        date_after_month = end_date_obj+ relativedelta(months=i) 
        fdateList.append(date_after_month.strftime("%d-%m-%Y"))            
    forecast_date=pd.DataFrame(fdateList,columns=[date_column])
        
    forecast_date['year'] = forecast_date[date_column].apply(lambda x: int(x[-4:]))
    forecast_date['month'] = forecast_date[date_column].apply(lambda x: int(x[3:5]))
    X_test=forecast_date[['year', 'month']]    
    forecasted_value = model_fit.predict(X_test)
    temp=[]
    fitt_temp=[]
    if(len(value_columns)>0):
        for x in forecasted_value:
            temp.append(x[0])
        forecasted_value=temp
        for x in fitted_data:            
            fitt_temp.append(x[0])
            fitted_data=fitt_temp
    return np.round(forecasted_value,3),model_fit,fitted_data  
# ********** Random Forest Regression Model for LSTM/CNN/RNN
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

def RNN_Model(step,end_date_obj,train_data2,sales_column,date_column):
    df2 =train_data2.copy()
    df2 = df2.reset_index()
    scaled, padded, target_scaler, look_back = _dl_prepare(df2, sales_column)
    X_train, y_train = _dl_windows(scaled, look_back)

    model = Sequential()
    model.add(SimpleRNN(units=64, activation='relu',return_sequences=True, input_shape=(look_back, X_train.shape[2])))
    model.add(Dropout(0.2))
    model.add(SimpleRNN(units=32,activation='relu'))
    model.add(Dense(1))

    model.compile(loss='mean_squared_error', optimizer='adam')
    model_fit = _dl_fit(model, X_train, y_train, epochs=500, batch_size=16)

    forecasted_value, fitted_data = _dl_forecast(model, scaled, padded, target_scaler, look_back, step)
    return np.round(forecasted_value,3),model_fit,fitted_data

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

def LSTM_Model(step,end_date_obj,train_data2,sales_column,date_column,value_columns):
    df2 =train_data2.copy()
    df2 = df2.reset_index()
    # Multivariate when feature columns are selected: target + features are the inputs, target is the output
    scaled, padded, target_scaler, look_back = _dl_prepare(df2, sales_column, value_columns)
    X_train, y_train = _dl_windows(scaled, look_back)

    model = Sequential()
    model.add(LSTM(units=128, activation=LeakyReLU(alpha=0.1),input_shape=(look_back, X_train.shape[2]), return_sequences=True))
    model.add(Dropout(0.2))
    model.add(LSTM(units=64,activation='relu', return_sequences=True))
    model.add(Dropout(0.2))
    model.add(LSTM(units=32,activation='relu', return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))

    model.compile(loss='mean_squared_error', optimizer='adam',metrics=['mae'])
    model_fit = _dl_fit(model, X_train, y_train, epochs=2000, batch_size=32)

    forecasted_value, fitted_data = _dl_forecast(model, scaled, padded, target_scaler, look_back, step)
    return np.round(forecasted_value,3),model_fit,fitted_data

# ********** Prophet Model ******************************
#
# Accuracy-focused Prophet with optional demand drivers (internal: price, promo,
# marketing ... / external: weather, index, competitor ...):
#   * Hyper-parameters (trend flexibility, seasonality mode / strength, yearly
#     Fourier order) are chosen by rolling-origin back-tests on the history,
#     scored with the same MAPE as the rest of the app (cal_mape).
#   * Drivers are added as Prophet regressors. For each driver the best lag
#     (0..12) is chosen by correlation with the target. A lag >= forecast
#     horizon means its future values are already known; otherwise future
#     values come from `future_drivers` (planned values, e.g. a promo
#     calendar) or are forecast (seasonal-naive / recent mean).
#   * Drivers are only kept if the back-test shows they improve MAPE, so weak
#     or noisy drivers cannot make the forecast worse.
#   * Seasonality set from the data frequency (no daily/weekly terms for
#     monthly data, low Fourier order instead of 12), non-negative output for
#     non-negative series, fits run in parallel threads.

import logging
from concurrent.futures import ThreadPoolExecutor

for _name in ("cmdstanpy", "prophet"):
    logging.getLogger(_name).disabled = True

_PROPHET_MIN_CORR = 0.3     # minimum |correlation| for a driver to be considered
_PROPHET_MAX_LAG = 12       # largest driver lag tried
_PROPHET_FOLDS = 6          # rolling-origin back-test windows (origins one period apart)
_PROPHET_MIN_GAIN = 0.10    # a tuned config must beat the default by >=10% ...
_PROPHET_MIN_WINS = 0.5     # ... and be better in at least half of the windows
_PROPHET_DRIVER_GAIN = 0.10 # drivers must cut back-test MAPE by >=10% ...
_PROPHET_DRIVER_WINS = 0.67 # ... and be better in at least 2/3 of the windows


def _prophet_period(time_freq):
    f = (time_freq or "").upper()
    if f.startswith(("M", "BM", "SM")):
        return 12
    if f.startswith("Q") or f.startswith("BQ"):
        return 4
    if f.startswith("W"):
        return 52
    if f.startswith(("D", "B")):
        return 7
    return 1


def _prophet_seasonality_kwargs(time_freq, n, yearly_order):
    """Prophet seasonality switches that match the data frequency."""
    f = (time_freq or "").upper()
    daily_like = f.startswith(("D", "B", "H", "T", "MIN", "S"))
    per_year = {12: 12, 4: 4, 52: 52, 7: 365}.get(_prophet_period(time_freq), 1)
    return {
        "yearly_seasonality": yearly_order if n >= 2 * per_year and per_year > 1 else False,
        "weekly_seasonality": daily_like and n >= 14,
        "daily_seasonality": f.startswith(("H", "T", "MIN", "S")),
    }


def _prophet_forecast_driver(history, steps, period):
    """Simple driver forecast: seasonal-naive if 2 seasons of history, else recent mean."""
    history = np.asarray(history, float)
    if period > 1 and len(history) >= 2 * period:
        return np.array([history[len(history) - period + (i % period)] for i in range(steps)])
    return np.full(steps, history[-min(len(history), max(period, 3)):].mean())


def _prophet_select_drivers(y, drivers):
    """Best lag per driver by |correlation|; keep drivers clearly above chance level."""
    selected = {}
    n = len(y)
    threshold = max(_PROPHET_MIN_CORR, 2.5 / np.sqrt(n))   # ~significance level for n points
    for col in drivers.columns:
        best_lag, best_corr = None, 0.0
        for lag in range(0, min(_PROPHET_MAX_LAG, n // 3) + 1):
            corr = y.corr(drivers[col].shift(lag))
            if pd.notna(corr) and abs(corr) > abs(best_corr) + 0.05:   # prefer smaller lags on near-ties
                best_lag, best_corr = lag, corr
        if best_lag is not None and abs(best_corr) >= threshold:
            selected[col] = best_lag
    return selected


def _prophet_design(ds, y, drivers, lags, step, time_freq, future_drivers=None):
    """Training frame and future frame (with lagged / forecast driver values)."""
    period = _prophet_period(time_freq)
    train = pd.DataFrame({"ds": ds.values, "y": y.values})
    future = pd.DataFrame({"ds": pd.date_range(ds.iloc[-1], periods=step + 1, freq=time_freq)[1:]})
    for col, lag in lags.items():
        hist = drivers[col].to_numpy(float)
        if future_drivers is not None and col in future_drivers:
            ahead = np.asarray(future_drivers[col], float)[:step]
            if len(ahead) < step:
                ahead = np.concatenate([ahead, _prophet_forecast_driver(hist, step - len(ahead), period)])
        else:
            ahead = _prophet_forecast_driver(hist, step, period)
        # clip spikes to the typical training range so one extreme value cannot dominate
        lo, hi = np.nanpercentile(hist, [2.5, 97.5])
        hist, ahead = np.clip(hist, lo, hi), np.clip(ahead, lo, hi)
        full = np.concatenate([hist, ahead])                     # driver over train + future
        shifted = pd.Series(full).shift(lag).bfill().to_numpy()  # value used at t = driver(t - lag)
        name = f"{col}_lag{lag}"
        train[name] = shifted[:len(hist)]
        future[name] = shifted[len(hist):]
    return train, future


def _prophet_fit_predict(train, future, cfg, time_freq, want_fitted=True):
    model = Prophet(
        growth="linear",
        changepoint_prior_scale=cfg["cps"],
        seasonality_prior_scale=cfg["sps"],
        seasonality_mode=cfg["mode"],
        changepoint_range=0.9,
        uncertainty_samples=0,   # only yhat is used -> much faster predict
        **_prophet_seasonality_kwargs(time_freq, len(train), cfg["order"]),
    )
    for col in train.columns:
        if col not in ("ds", "y"):
            model.add_regressor(col, prior_scale=cfg["sps"], standardize=True)
    model.fit(train)
    fitted = model.predict(train.drop(columns="y"))["yhat"].to_numpy() if want_fitted else None
    forecast = model.predict(future)["yhat"].to_numpy()
    return model, fitted, forecast


def _prophet_cv_score(ds, y, drivers, step, time_freq, cfg, origins):
    """Average hold-out MAPE over rolling origins (drivers re-forecast inside each fold)."""
    errors = []
    for o in origins:
        train, future = _prophet_design(ds.iloc[:o], y.iloc[:o],
                                        drivers.iloc[:o] if drivers is not None else None,
                                        cfg["lags"], step, time_freq)
        _, _, pred = _prophet_fit_predict(train, future, cfg, time_freq, want_fitted=False)
        errors.append(cal_mape(y.iloc[o:o + step].to_numpy(), pred, len(pred)))
    return np.asarray(errors, float)


def _prophet_scores(ds, y, drivers, step, time_freq, configs, origins):
    """Per-window back-test MAPE of every config, fitted in parallel threads."""
    def score(cfg):
        try:
            return _prophet_cv_score(ds, y, drivers, step, time_freq, cfg, origins)
        except Exception:
            return np.full(len(origins), np.inf)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        return list(pool.map(score, configs))


def _prophet_pick(configs, fold_scores, min_gain, min_wins):
    """configs[0] is the reference; another config wins only if it is clearly and
    consistently better (lower mean MAPE by `min_gain` and better in `min_wins` of windows)."""
    means = [float(np.mean(f)) for f in fold_scores]
    best = int(np.argmin(means))
    if best != 0:
        wins = float(np.mean(fold_scores[best] < fold_scores[0]))
        if means[best] < means[0] * (1 - min_gain) and wins >= min_wins:
            return configs[best], means[best]
    return configs[0], means[0]


def PROPHET_Model(step, end_date_obj, train_data2, sales_column, date_column, time_freq,
                  value_columns=None, future_drivers=None):
    """
    Prophet forecast. `value_columns` = demand-driver columns (optional),
    `future_drivers` = optional DataFrame/dict with planned future driver values
    (one row per forecast step). Returns (forecast, future_frame, fitted).
    """
    df2 = train_data2.copy().reset_index()
    ds = pd.to_datetime(df2[date_column]).reset_index(drop=True)
    y = df2[sales_column].astype(float).reset_index(drop=True)
    n = len(y)

    driver_cols = [c for c in (value_columns or []) if c in df2.columns and c != sales_column]
    drivers = (df2[driver_cols].apply(pd.to_numeric, errors="coerce").ffill().bfill().reset_index(drop=True)
               if driver_cols else None)
    positive = bool((y > 0).all())
    # reference = Prophet defaults close to the previous implementation
    base = {"cps": 0.05, "sps": 10.0, "mode": "additive", "order": 10, "lags": {}}
    min_train = max(12, 2 * step)
    origins = sorted(o for o in (n - step - k for k in range(_PROPHET_FOLDS)) if o >= min_train)

    # drivers + lags are chosen only on data before the first back-test window (no leakage)
    cut = origins[0] if origins else n
    driver_lags = (_prophet_select_drivers(y.iloc[:cut], drivers.iloc[:cut])
                   if drivers is not None and cut >= 24 else {})

    best, best_score = base, None
    if origins:
        # stage 1: trend flexibility, seasonality mode and yearly Fourier order (no drivers)
        stage1 = [base] + [dict(base, cps=c, mode=m, order=o)
                           for c in (0.01, 0.05, 0.2)
                           for m in (("additive", "multiplicative") if positive else ("additive",))
                           for o in (3, 6, 10)
                           if (c, m, o) != (base["cps"], base["mode"], base["order"])]
        best, best_score = _prophet_pick(stage1, _prophet_scores(ds, y, drivers, step, time_freq, stage1, origins),
                                         _PROPHET_MIN_GAIN, _PROPHET_MIN_WINS)
        # stage 2: drivers - none, each selected driver alone, all selected drivers
        if driver_lags:
            sets = [{}] + [{c: l} for c, l in driver_lags.items()] + ([driver_lags] if len(driver_lags) > 1 else [])
            stage2 = [dict(best, lags=l) for l in sets]
            best, best_score = _prophet_pick(stage2, _prophet_scores(ds, y, drivers, step, time_freq, stage2, origins),
                                             _PROPHET_DRIVER_GAIN, _PROPHET_DRIVER_WINS)

    train, future = _prophet_design(ds, y, drivers, best["lags"], step, time_freq, future_drivers)
    model, fitted, forecasted_value = _prophet_fit_predict(train, future, best, time_freq)
    if (y >= 0).all():
        fitted, forecasted_value = np.clip(fitted, 0, None), np.clip(forecasted_value, 0, None)

    used = ", ".join(f"{c} (lag {l})" for c, l in best["lags"].items()) or "none"
    print(f"PROPHET config: cps={best['cps']} mode={best['mode']} yearly_order={best['order']} "
          f"drivers={used} (candidates: {driver_lags or 'none'})"
          + (f"  back-test MAPE={best_score:.2f}" if best_score is not None else ""))
    print("PROPHET forecasted Value", np.round(forecasted_value, 3))
    return np.round(forecasted_value, 3), future, fitted

# ================================================================ Lag-Llama
#
# Accuracy-focused Lag-Llama pipeline (zero-shot and fine-tuned):
#   * Out-of-sample metrics: the last `test` points are held out, the model
#     forecasts them from the history before them, and MAPE / MAE / RMSE are
#     computed on that hold-out (previously metrics were reported on windows the
#     tuned model had trained on, and "fitted" values were just the actuals).
#   * Real future forecast: the final forecast starts after the last observed
#     date (previously make_evaluation_predictions returned a back-test of the
#     last `step` known points, labelled as future dates).
#   * Real fitted values: rolling one-step-ahead predictions over the history,
#     batched into a single predict call, so the train MAPE is meaningful.
#   * Median of the sample paths as point forecast (more robust than the mean
#     of a Student-t), fixed number of samples, non-negative samples for
#     non-negative series, fixed random seed for reproducible results.
#   * Zero-shot: context length is chosen by rolling back-test on windows
#     before the hold-out.
#   * Fine-tuned: trained on data before the validation window with early
#     stopping on validation loss; the best checkpoint is kept, and the
#     pre-trained weights are used instead if fine-tuning does not beat them on
#     the validation window.

import functools
import tempfile
from gluonts.dataset.common import ListDataset
from lightning.pytorch.callbacks import EarlyStopping as _PLEarlyStopping

_LAG_LLAMA_CKPT = "lag-llama.ckpt"
_LAG_LLAMA_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_LAG_LLAMA_SAMPLES = 100          # sample paths per forecast
_LAG_LLAMA_FIT_SAMPLES = 50       # sample paths per one-step fitted value
_LAG_LLAMA_SEED = 42


@functools.lru_cache(maxsize=1)
def _lag_llama_model_kwargs():
    """Read the checkpoint hyper-parameters once per process."""
    ckpt = torch.load(_LAG_LLAMA_CKPT, map_location=_LAG_LLAMA_DEVICE, weights_only=True)
    return ckpt["hyper_parameters"]["model_kwargs"]


def _lag_llama_period_freq(freq):
    """Map an offset alias ('MS', 'QS-OCT', ...) to a Period alias ('M', 'Q-OCT', ...)."""
    try:
        pd.Period("2020-01-01", freq=freq)
        return freq
    except Exception:
        base, sep, anchor = freq.partition("-")
        return base[:-1] + sep + anchor


def _lag_llama_seed():
    torch.manual_seed(_LAG_LLAMA_SEED)
    np.random.seed(_LAG_LLAMA_SEED)


def _lag_llama_estimator(prediction_length, context_length, num_samples, nonnegative,
                         rope_horizon, from_ckpt=True, **kwargs):
    args = _lag_llama_model_kwargs()
    return LagLlamaEstimator(
        ckpt_path=_LAG_LLAMA_CKPT if from_ckpt else None,
        prediction_length=prediction_length,
        context_length=context_length,
        input_size=args["input_size"],
        n_layer=args["n_layer"],
        n_embd_per_head=args["n_embd_per_head"],
        n_head=args["n_head"],
        scaling=args["scaling"],
        time_feat=args["time_feat"],
        # linear RoPE scaling so contexts longer than the pre-training one work
        rope_scaling={"type": "linear",
                      "factor": max(1.0, (context_length + rope_horizon) / args["context_length"])},
        nonnegative_pred_samples=nonnegative,
        batch_size=64,
        num_parallel_samples=num_samples,
        device=_LAG_LLAMA_DEVICE,
        **kwargs,
    )


def _lag_llama_predictor(module, prediction_length, context_length, num_samples, nonnegative, rope_horizon):
    """Wrap (possibly fine-tuned) weights in a predictor for any horizon."""
    est = _lag_llama_estimator(prediction_length, context_length, num_samples, nonnegative,
                               rope_horizon, from_ckpt=False)
    new_module = est.create_lightning_module()
    new_module.load_state_dict(module.state_dict(), strict=False)
    new_module.eval()
    return est.create_predictor(est.create_transformation(), new_module)


def _lag_llama_dataset(values, start, freq, ends):
    """One dataset entry per history length in `ends` (all share the same start)."""
    return ListDataset([{"start": start, "target": values[:e]} for e in ends], freq=freq)


def _lag_llama_median(predictor, values, start, freq, ends):
    """Median forecast for every history length in `ends` -> array (len(ends), horizon)."""
    _lag_llama_seed()
    forecasts = predictor.predict(_lag_llama_dataset(values, start, freq, ends))
    return np.array([f.quantile(0.5) for f in forecasts])


def _lag_llama_mape(actual, pred):
    actual, pred = np.asarray(actual, float).ravel(), np.asarray(pred, float).ravel()
    return cal_mape(actual, pred, len(actual))


def _lag_llama_backtest(predictor, values, start, freq, horizon, origins):
    """Average MAPE of `horizon`-step forecasts made from each origin."""
    preds = _lag_llama_median(predictor, values, start, freq, origins)
    return float(np.mean([_lag_llama_mape(values[o:o + horizon], p) for o, p in zip(origins, preds)]))


def _lag_llama_split(n, step):
    """Hold-out (test) size and validation origins that end before the test window."""
    test = max(1, min(step, n // 5))
    val_origins = [n - test - k * test for k in range(1, 4) if n - test - k * test >= 8]
    return test, val_origins


def _lag_llama_finetune(values, start, freq, context_length, horizon, nonnegative):
    """Fine-tune on `values` with early stopping; validation = last `horizon` points."""
    _lag_llama_seed()
    est = _lag_llama_estimator(
        horizon, context_length, _LAG_LLAMA_SAMPLES, nonnegative, horizon,
        lr=1e-4, aug_prob=0.5, dropout=0.1, num_batches_per_epoch=20,
        trainer_kwargs={"max_epochs": 30, "enable_progress_bar": False, "enable_model_summary": False,
                        "callbacks": [_PLEarlyStopping(monitor="val_loss", patience=5, mode="min")],
                        "default_root_dir": None},  # set below
    )
    train_ds = ListDataset([{"start": start, "target": values[:-horizon]}], freq=freq)
    val_ds = ListDataset([{"start": start, "target": values}], freq=freq)
    # checkpoints go to a temporary folder that is deleted after training
    with tempfile.TemporaryDirectory(prefix="lagllama_", ignore_cleanup_errors=True) as root:
        est.trainer_kwargs["default_root_dir"] = root
        with _trust_lightning_logs_checkpoints(root):
            predictor = est.train(train_ds, validation_data=val_ds, cache_data=True, shuffle_buffer_length=1000)
        return predictor.prediction_net


@contextlib.contextmanager
def _trust_lightning_logs_checkpoints(root="."):
    # gluonts reloads the best checkpoint after training with torch.load(weights_only=True), but the
    # checkpoint Lag-Llama just wrote to <root>/lightning_logs/ also pickles its hyperparameters
    # (functools.partial etc.), which weights-only loading rejects. Load only those self-generated
    # files with weights_only=False; every other torch.load keeps the safe default.
    logs_dir = os.path.abspath(os.path.join(root, "lightning_logs"))
    original_load = torch.load

    def load(f, *args, **kwargs):
        if isinstance(f, (str, os.PathLike)) and os.path.abspath(f).startswith(logs_dir + os.sep):
            kwargs["weights_only"] = False
        return original_load(f, *args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original_load


def _lag_llama_run(step, train_data2, sales_column, time_freq, tuned):
    series = train_data2[sales_column].astype("float32")
    values = series.to_numpy()
    n = len(values)
    freq = _lag_llama_period_freq(time_freq)
    start = pd.Period(series.index[0], freq=freq)
    nonnegative = bool(np.nanmin(values) >= 0)
    test, val_origins = _lag_llama_split(n, step)
    pretrained = _lag_llama_estimator(1, 32, _LAG_LLAMA_SAMPLES, nonnegative, step).create_lightning_module()

    def predictor_for(module, horizon, ctx, samples=_LAG_LLAMA_SAMPLES):
        return _lag_llama_predictor(module, horizon, ctx, samples, nonnegative, step)

    # ---- choose the context length on validation windows (never on the test window)
    # (back-tests on the sample data: 16-24 work best for short monthly series)
    candidates = [c for c in (16, 24, 32, 48, 64) if c == 24 or c <= n - test]
    context_length, best_val = 24, None
    if val_origins and len(candidates) > 1:
        for ctx in candidates:
            score = _lag_llama_backtest(predictor_for(pretrained, test, ctx), values, start, freq, test, val_origins)
            if best_val is None or score < best_val:
                context_length, best_val = ctx, score

    # ---- weights: pre-trained, or fine-tuned on the data before the test window
    module, label = pretrained, "zero-shot"
    if tuned:
        history = values[:n - test]
        if len(history) >= 2 * test + 8:
            finetuned = _lag_llama_finetune(history, start, freq, context_length, test, nonnegative)
            # validation window = last `test` points of `history` (unseen by the optimiser)
            val_origin = [len(history) - test]
            zs = _lag_llama_backtest(predictor_for(pretrained, test, context_length), values, start, freq, test, val_origin)
            ft = _lag_llama_backtest(predictor_for(finetuned, test, context_length), values, start, freq, test, val_origin)
            print(f"Lag-Llama validation MAPE: zero-shot={zs:.2f} fine-tuned={ft:.2f}")
            if ft <= zs:
                module, label = finetuned, "fine-tuned"
        else:
            print("Lag-Llama: series too short to fine-tune, using pre-trained weights")

    # ---- out-of-sample test metrics on the hold-out
    test_pred = _lag_llama_median(predictor_for(module, test, context_length), values, start, freq, [n - test])[0]
    actual_test = values[n - test:]
    mae = float(np.mean(np.abs(actual_test - test_pred)))
    rmse = float(np.sqrt(np.mean((actual_test - test_pred) ** 2)))
    mape = min(_lag_llama_mape(actual_test, test_pred), 99)

    # ---- fitted values: rolling one-step-ahead predictions over the history
    one_step = predictor_for(module, 1, context_length, _LAG_LLAMA_FIT_SAMPLES)
    fitted = np.empty(n, dtype=float)
    fitted[0] = values[0]
    fitted[1:] = _lag_llama_median(one_step, values, start, freq, range(1, n))[:, 0]
    train_mape = _lag_llama_mape(values[1:], fitted[1:])

    # ---- future forecast from the full history
    future_predictor = predictor_for(module, step, context_length)
    forecasted_value = _lag_llama_median(future_predictor, values, start, freq, [n])[0]

    print(f"Lag-Llama ({label}, context={context_length}) forecast", np.round(forecasted_value, 3))
    print(f"Lag-Llama train MAPE={train_mape:.2f}  test MAPE={mape:.2f}  MAE={mae:.3f}  RMSE={rmse:.3f}")
    return np.round(forecasted_value, 3), future_predictor, fitted, mae, mape, rmse


def Lagllama_Model(step, end_date_obj, train_data2, sales_column, date_column, time_freq):
    return _lag_llama_run(step, train_data2, sales_column, time_freq, tuned=False)


def Lagllama_Model_Tuned(step, end_date_obj, train_data2, sales_column, date_column, time_freq):
    return _lag_llama_run(step, train_data2, sales_column, time_freq, tuned=True)
