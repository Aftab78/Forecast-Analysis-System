"""SilverKite worker: runs inside the separate greykite environment (.venv-greykite), not the main app.

greykite pins pandas<2, numpy 1.26, scikit-learn 1.3 and holidays 0.13, which conflict with the main
environment (Prophet, neuralforecast), so models/silverkite.py runs this script in its own interpreter.

Protocol: one JSON object on stdin, one JSON object on stdout.
    in:  {"ts": ["2024-01-01", ...], "y": [120.5, ...], "freq": "MS", "horizon": 6}
    out: {"fitted": [...], "forecast": [...]}          or  {"error": "..."}
This file must only import greykite and its dependencies: it is run with `python -I`, outside the project.
"""
import json
import sys
import warnings


def main():
    request = json.load(sys.stdin)
    result_stream = sys.stdout
    sys.stdout = sys.stderr          # greykite logs to stdout: keep it clear for the JSON result
    warnings.simplefilter("ignore")
    try:
        import pandas as pd
        from greykite.framework.templates.autogen.forecast_config import (EvaluationPeriodParam, ForecastConfig,
                                                                          MetadataParam)
        from greykite.framework.templates.forecaster import Forecaster

        df = pd.DataFrame({"ts": pd.to_datetime(request["ts"]), "y": request["y"]})
        config = ForecastConfig(
            model_template="SILVERKITE",
            forecast_horizon=int(request["horizon"]),
            coverage=None,
            metadata_param=MetadataParam(time_col="ts", value_col="y", freq=request.get("freq")),
            # the app does its own train/test scoring: skip greykite's cross-validation and backtest
            evaluation_period_param=EvaluationPeriodParam(cv_max_splits=0, test_horizon=0),
        )
        out = Forecaster().run_forecast_config(df=df, config=config).forecast.df
        n = len(df)
        result = {"fitted": out["forecast"].iloc[:n].astype(float).tolist(),
                  "forecast": out["forecast"].iloc[n:].astype(float).tolist()}
    except Exception as e:  # reported back to the app as a model error
        result = {"error": f"{type(e).__name__}: {e}"}
    json.dump(result, result_stream)


if __name__ == "__main__":
    main()
