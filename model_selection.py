'''
Created on 04-February-2025

@author: AFTAB HASSAN

Optimised: every expensive statistic (ADF test, seasonal decomposition, ACF,
Ljung-Box) is computed at most once per call and shared between the checks.
The model recommendations are identical to the original implementation.
'''

import warnings
# Suppress RuntimeWarnings globally
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
from scipy.stats import chi2
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.tsa.seasonal import seasonal_decompose

threshold_autocorr = 0.3     # ACF threshold used by the complexity check
threshold_dependency = 0.4   # ACF threshold for long-term dependencies
threshold_variability = 0.1  # Threshold for noise/variability
NUMERIC_TYPES = ['float64', 'int64']


# ---------------------------------------------------------------- individual checks

def check_datavariate(df):
    """True = univariate, False = multivariate."""
    return len(df.select_dtypes(include=NUMERIC_TYPES).columns) <= 1


def check_stationarity(values):
    """Augmented Dickey-Fuller test (p <= 0.05 -> stationary)."""
    if values.max() == values.min():
        return True  # constant series is stationary
    try:
        return adfuller(values)[1] <= 0.05
    except Exception:
        return False


def decompose(series, freq):
    """Single seasonal decomposition shared by the seasonality and trend checks."""
    if len(series) < freq * 2:
        return None
    return seasonal_decompose(series, period=freq, model='additive')


def check_seasonality(decomposition):
    return decomposition is not None and np.std(decomposition.seasonal) > 0.01


def check_trends(decomposition):
    if decomposition is None:
        return False
    trend = decomposition.trend
    return np.std(trend.fillna(trend.mean())) > 0.01


def compute_acf(values):
    """ACF up to lag n/2 (FFT based), computed once and reused."""
    nlag = int(len(values) * 0.5)
    try:
        return acf(values, nlags=nlag, fft=True)
    except Exception as e:
        print(f"Error: {e}")
        return None


def check_long_term_dependencies(acf_values, threshold=threshold_dependency):
    return acf_values is not None and bool(np.any(np.abs(acf_values[1:]) > threshold))


def check_non_linear(values, acf_values):
    """Ljung-Box test at lag n/2, using the already computed ACF."""
    n = len(values)
    lag = int(n * 0.5)
    if acf_values is None or lag < 1:
        return False
    k = np.arange(1, lag + 1)
    q_stat = n * (n + 2) * np.sum(acf_values[1:lag + 1] ** 2 / (n - k))
    return chi2.sf(q_stat, lag) < 0.05


def check_complexity(univariate, values, acf_values):
    # NOTE: kept identical to the original logic -> univariate data is always
    # flagged as complex (the original comment said "multivariate" but
    # check_datavariate returns True for univariate).
    if univariate:
        return True
    if acf_values is not None and np.any(np.abs(acf_values[1:]) > threshold_autocorr):
        return True
    if check_non_linear(values, acf_values):
        return True
    # The original variability check computed np.std(series.all()) which is
    # always 0, so it can never flag complexity; it is skipped here.
    return False


# ---------------------------------------------------------------- model selection

def _stationarity(values):
    result = check_stationarity(values)
    print("Stationarity flag is ", result)
    return result


def forecast_model_selection_algorithm(df, freq=12):
    numeric_cols = df.select_dtypes(include=NUMERIC_TYPES).columns
    if len(numeric_cols) == 0:
        raise ValueError("No numeric column found for model selection.")

    series = df[numeric_cols[0]]
    values = series.to_numpy(dtype=float)

    univariate = len(numeric_cols) <= 1
    print("Data Uni-variate flag is ", univariate)

    decomposition = decompose(series, freq)
    seasonality = check_seasonality(decomposition)
    print("Seasonality flag is ", seasonality)

    trends = check_trends(decomposition)
    print("Trends flag is ", trends)

    acf_values = compute_acf(values)
    dependency = check_long_term_dependencies(acf_values)
    print("Long-Term Dependencies flag is ", dependency)

    complexity = check_complexity(univariate, values, acf_values)
    print("Data COMPLEXITY flag is ", complexity)

    stat_models, ml_models, dl_models = ["ARIMA"], [], []

    if univariate:
        if complexity:
            if dependency:
                dl_models.append("LSTM")
                ml_models.append("XGboost Regression")
                if seasonality:
                    stat_models.append("Holt-Winters")
        elif _stationarity(values):  # ADF is the slowest test -> run only when needed
            if seasonality and trends:
                stat_models += ["Holt-Winters", "SARIMA"]
                ml_models.append("Voting Regression")
                dl_models.append("PROPHET")
            elif seasonality:
                stat_models += ["SARIMA", "ARIMA"]
                ml_models += ["Random Forest", "XGboost Regression"]
            else:
                ml_models += ["Random Forest", "XGboost Regression"]
        else:
            ml_models.append("Random Forest")
    else:  # Multivariate
        if complexity:
            if dependency:
                dl_models.append("LSTM")
                ml_models += ["XGboost Regression", "Voting Regression"]
            else:
                dl_models += ["RNN", "CNN"]
                ml_models += ["Random Forest", "XGboost Regression"]
        else:
            ml_models.append("Random Forest")

    return {
        'STATS': list(dict.fromkeys(stat_models)),
        'ML': list(dict.fromkeys(ml_models)),
        'DL': list(dict.fromkeys(dl_models)),
    }
