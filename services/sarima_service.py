"""SARIMA service: seasonal ARIMA with orders chosen by AIC grid search."""
from fastapi import APIRouter

from models.sarima import SARIMA_Model, evaluate_sarima_order
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    order, seasonal_order = evaluate_sarima_order(inp.y, inp.period)
    forecast, fit = SARIMA_Model(periods, inp.y, order, seasonal_order)
    return ModelOutput("SARIMA", forecast, fit.fittedvalues)


SPEC = ModelSpec(key="SARIMA", slug="sarima", group="Statistics", engine="statsmodels",
                 multivariate=False, run=run, summary="Seasonal ARIMA with orders chosen by AIC")
router = APIRouter(prefix="/api/models", tags=["Statistics models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def sarima_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
