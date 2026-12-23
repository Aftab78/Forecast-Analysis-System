"""ARIMA service: Nixtla statsforecast AutoARIMA (orders chosen automatically, seasonal when possible)."""
from fastapi import APIRouter

from models.arima import ARIMA_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, fitted, _ = ARIMA_Model(periods, inp.y, season_length=inp.period)
    return ModelOutput("ARIMA", forecast, fitted)


SPEC = ModelSpec(key="ARIMA", slug="arima", group="Statistics", engine="statsforecast",
                 multivariate=False, run=run, summary="AutoARIMA (Nixtla statsforecast)")
router = APIRouter(prefix="/api/models", tags=["Statistics models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def arima_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
