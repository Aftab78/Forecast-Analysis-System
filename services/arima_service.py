"""ARIMA service: (p, d, q) chosen by AIC grid search, then fit and forecast."""
from fastapi import APIRouter

from models.arima import ARIMA_Model, evaluate_arima_order
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    order = evaluate_arima_order(inp.y)
    forecast, fit = ARIMA_Model(periods, inp.y, order)
    return ModelOutput("ARIMA", forecast, fit.fittedvalues)


SPEC = ModelSpec(key="ARIMA", slug="arima", group="Statistics", engine="statsmodels",
                 multivariate=False, run=run, summary="ARIMA with (p, d, q) chosen by AIC")
router = APIRouter(prefix="/api/models", tags=["Statistics models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def arima_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
