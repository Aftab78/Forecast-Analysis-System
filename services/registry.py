"""All model services: their specs (looked up by the model name the UI sends) and their routers."""
from typing import Dict, List

from fastapi import APIRouter

from services import (arima_service, chronos_service, cnn_service, deepar_service, holt_winters_service,
                      lag_llama_service, linear_regression_service, lstm_service, mlp_service, nbeats_service,
                      nhits_service, poly_regression_service, prophet_service, random_forest_service, rnn_service,
                      sarima_service, silverkite_service, stemgnn_service, svr_service, tcn_service,
                      timesfm_service, voting_service, xgboost_service)
from services.base import ModelSpec

SERVICE_MODULES = [holt_winters_service, arima_service, sarima_service,
                   linear_regression_service, poly_regression_service,
                   random_forest_service, svr_service, xgboost_service, voting_service, silverkite_service,
                   rnn_service, cnn_service, prophet_service, lstm_service,
                   nhits_service, nbeats_service, mlp_service, tcn_service, stemgnn_service, deepar_service,
                   lag_llama_service, chronos_service, timesfm_service]

SPECS: Dict[str, ModelSpec] = {}
for _module in SERVICE_MODULES:
    for _spec in (getattr(_module, "SPEC", None), getattr(_module, "TUNED_SPEC", None)):
        if _spec is not None:
            SPECS[_spec.key] = _spec

ROUTERS: List[APIRouter] = [m.router for m in SERVICE_MODULES]


def catalog() -> List[dict]:
    """Description of every model service, for GET /api/models."""
    return [{"model": s.key, "group": s.group, "engine": s.engine, "multivariate": s.multivariate,
             "endpoint": f"/api/models/{s.slug}", "summary": s.summary} for s in SPECS.values()]
