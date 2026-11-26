"""Shared helpers for all forecasting models: warning filters, MAPE and calendar features."""
import math
import warnings

warnings.filterwarnings(action="ignore", category=FutureWarning)
warnings.simplefilter("ignore")
from statsmodels.tools.sm_exceptions import ConvergenceWarning  # noqa: E402

warnings.simplefilter("ignore", ConvergenceWarning)

import pandas as pd  # noqa: E402
from dateutil.relativedelta import relativedelta  # noqa: E402


def cal_mape(actual_data, fit_data, term):
    """MAPE (%) over the last `term` points. Points with an APE of 100% or more are skipped;
    returns 99 when no point qualifies and 0 when the result is NaN."""
    lastActualData = actual_data[-term:]
    lastFitData = fit_data[-term:]
    i = 0
    count = 0
    ape = 0
    for actualVal in lastActualData:
        if actualVal != 0:
            val = (abs(actualVal - lastFitData[i]) / actualVal) * 100
            if val < 100:
                count = count + 1
                ape = ape + val
        i = i + 1

    mape_cal = ape / count if count != 0 else 99
    return 0 if math.isnan(mape_cal) else mape_cal


def calendar_frame(train_data2, date_column):
    """Training frame with `year` / `month` feature columns (used by the regression models)."""
    train_data = train_data2.copy().reset_index()
    train_data["year"] = train_data[date_column].dt.year
    train_data["month"] = train_data[date_column].dt.month
    return train_data


def future_calendar(end_date_obj, step):
    """`year` / `month` features of the `step` months after `end_date_obj`."""
    dates = [end_date_obj + relativedelta(months=i) for i in range(1, step + 1)]
    return pd.DataFrame({"year": [d.year for d in dates], "month": [d.month for d in dates]})


def first_output(values):
    """First column of a multi-output prediction (the target when feature columns are modelled too)."""
    return [x[0] for x in values]
