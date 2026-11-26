"""All model services: their specs (looked up by the model name the UI sends) and their routers."""
from typing import Dict, List

from fastapi import APIRouter

from services import (arima_service, cnn_service, holt_winters_service, lag_llama_service, lstm_service,
                      prophet_service, random_forest_service, rnn_service, sarima_service, svr_service,
                      voting_service, xgboost_service)
from services.base import ModelSpec

SERVICE_MODULES = [holt_winters_service, arima_service, sarima_service,
                   random_forest_service, svr_service, xgboost_service, voting_service,
                   rnn_service, cnn_service, prophet_service, lstm_service, lag_llama_service]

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
