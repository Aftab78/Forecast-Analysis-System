'''
Created on 20-January-2025

@author: AFTAB HASSAN

Missing-value handlers. Every handler takes a DataFrame (usually indexed by date)
and returns a NEW DataFrame with the numeric columns imputed; the input is never
modified.
'''

import warnings
warnings.filterwarnings(action='ignore', category=FutureWarning)
warnings.simplefilter('ignore')

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import RandomForestRegressor


# ---------------------------------------------------------------- helpers

def _numeric_cols(df):
    return df.select_dtypes(include=[np.number]).columns


def _cols_with_missing(df):
    cols = _numeric_cols(df)
    return [c for c in cols if df[c].isnull().any() and df[c].notnull().any()]


def _simple_impute(df, strategy):
    """SimpleImputer drops all-NaN columns, so only impute columns that have data."""
    df_filled = df.copy()
    cols = [c for c in _numeric_cols(df) if df[c].notnull().any()]
    if cols:
        df_filled[cols] = SimpleImputer(strategy=strategy).fit_transform(df[cols])
    return df_filled


def _interpolate_fill(series):
    """Linear interpolation; edges filled with the nearest known value."""
    return series.interpolate(method='linear', limit_direction='both')


def _time_features(index):
    """Position + calendar features (if the index is datetime)."""
    feats = pd.DataFrame({'pos': np.arange(len(index), dtype=float)}, index=index)
    if isinstance(index, pd.DatetimeIndex):
        feats['month'] = index.month
        feats['dayofweek'] = index.dayofweek
        feats['dayofyear'] = index.dayofyear
        feats['quarter'] = index.quarter
    return feats


# ---------------------------------------------------------------- methods

def mean_case(df):
    print("I am in mean")
    return _simple_impute(df, 'mean')


def median_case(df):
    print("I am in median")
    return _simple_impute(df, 'median')


def mode_case(df):
    print("I am in mode")
    return _simple_impute(df, 'most_frequent')


def forward_fill_case(df):
    print("I am in Forward Fill")
    return df.ffill().bfill()


def backward_fill_case(df):
    print("I am in Backward Fill")
    return df.bfill().ffill()


def linear_interpolation_case(df):
    print("I am in linear interpolation")
    df_filled = df.copy()
    for column in _numeric_cols(df):
        df_filled[column] = _interpolate_fill(df[column])
    return df_filled


def polynomial_interpolation_case(df, degree=3):
    print("I am in Polynomial Interpolation")
    df_filled = df.copy()
    x = np.arange(len(df), dtype=float)   # positional x works for any index type

    for column in _cols_with_missing(df):
        known = df[column].notnull().to_numpy()
        if known.sum() >= degree + 1:
            coeffs = np.polyfit(x[known], df[column].to_numpy()[known], degree)
            df_filled.loc[~known, column] = np.polyval(coeffs, x[~known])
        else:
            print(f"Not enough points to perform polynomial interpolation for {column}")
            df_filled[column] = _interpolate_fill(df[column])
    return df_filled


def k_nearest_case(df):
    print("I am in K-Nearest")
    df_filled = df.copy()
    cols = [c for c in _numeric_cols(df) if df[c].notnull().any()]
    if not cols:
        return df_filled

    n_neighbors = 3 if len(df) > 6 else 1
    # Neighbours are found using time position + all numeric columns. Imputing a
    # single column on its own (as before) gives no distance information and
    # just returns the column mean.
    features = pd.concat([_time_features(df.index)[['pos']], df[cols]], axis=1)
    scale = features.std().replace(0, 1)
    center = features.mean()
    scaled = (features - center) / scale

    imputed = KNNImputer(n_neighbors=n_neighbors).fit_transform(scaled)
    imputed = pd.DataFrame(imputed, index=df.index, columns=features.columns) * scale + center
    df_filled[cols] = imputed[cols].to_numpy()
    return df_filled


def random_forest_case(df, n_estimators=200, random_state=42):
    """
    Random-Forest imputation. For each column with gaps a RandomForestRegressor
    is trained on the rows where the value is known, using:
      * time features (position, month, day-of-week, ...)
      * the neighbouring values (lag/lead 1 and 2) of the column itself
      * the other numeric columns
    Neighbours / other columns are pre-filled with linear interpolation so the
    model always has complete inputs.
    """
    print("I am in Random Forest")
    df_filled = df.copy()
    numeric_cols = [c for c in _numeric_cols(df) if df[c].notnull().any()]
    target_cols = _cols_with_missing(df)
    if not target_cols:
        return df_filled

    base = _time_features(df.index)
    prefilled = {c: _interpolate_fill(df[c]) for c in numeric_cols}

    for column in target_cols:
        known = df[column].notnull().to_numpy()
        if known.sum() < 5:   # too little data to train a forest
            df_filled[column] = prefilled[column]
            continue

        X = base.copy()
        own = prefilled[column]
        for k in (1, 2):
            X[f'lag{k}'] = own.shift(k)
            X[f'lead{k}'] = own.shift(-k)
        for other in numeric_cols:
            if other != column:
                X[other] = prefilled[other]
        X = X.bfill().ffill()

        model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
        model.fit(X[known], df[column][known])
        df_filled.loc[~known, column] = model.predict(X[~known])

    return df_filled


# ---------------------------------------------------------------- best method

CANDIDATES = {
    "mean": mean_case,
    "median": median_case,
    "forward_fill": forward_fill_case,
    "backward_fill": backward_fill_case,
    "linear_interpolation": linear_interpolation_case,
    "polynomial_interpolation": polynomial_interpolation_case,
    "k_nearest": k_nearest_case,
    "random_forest": random_forest_case,
}


def choose_best_method(df, mask_fraction=0.1, random_state=42):
    """
    Pick the best imputation method per column by hiding a random sample of
    known values, imputing them with every candidate method and keeping the one
    with the lowest RMSE. The chosen method is then applied to the real gaps.
    """
    df_filled = df.copy()
    target_cols = _cols_with_missing(df)
    if not target_cols:
        return df_filled

    rng = np.random.default_rng(random_state)
    for column in target_cols:
        known_pos = np.flatnonzero(df[column].notnull().to_numpy())
        n_mask = max(1, int(len(known_pos) * mask_fraction))
        if len(known_pos) - n_mask < 5:
            # not enough data to evaluate -> safe default for time series
            df_filled[column] = _interpolate_fill(df[column])
            print(f"Best method for {column}: linear_interpolation (too few points to evaluate)")
            continue

        hidden = rng.choice(known_pos, size=n_mask, replace=False)
        test_df = df.copy()
        test_df.iloc[hidden, test_df.columns.get_loc(column)] = np.nan
        truth = df[column].iloc[hidden].to_numpy()

        scores = {}
        for name, method in CANDIDATES.items():
            try:
                pred = method(test_df)[column].iloc[hidden].to_numpy()
                if not np.isnan(pred).any():
                    scores[name] = np.sqrt(np.mean((pred - truth) ** 2))
            except Exception as e:
                print(f"{name} failed for {column}: {e}")

        best = min(scores, key=scores.get) if scores else "linear_interpolation"
        print(f"Best method for {column}: {best} (RMSE scores: "
              + ", ".join(f"{k}={v:.3f}" for k, v in sorted(scores.items(), key=lambda kv: kv[1])) + ")")
        df_filled[column] = CANDIDATES[best](df)[column]

    return df_filled
