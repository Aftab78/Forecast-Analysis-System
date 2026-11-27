"""SilverKite service: LinkedIn's greykite forecaster (trend, seasonality, holidays, changepoints), univariate."""
from fastapi import APIRouter

from models.silverkite import SilverKite_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, fitted = SilverKite_Model(periods, inp.data, inp.value_column, inp.time_freq)
    return ModelOutput("SilverKite", forecast, fitted)


SPEC = ModelSpec(key="SilverKite", slug="silverkite", group="Machine Learning", engine="greykite",
                 multivariate=False, run=run,
                 summary="SilverKite (LinkedIn greykite): trend, seasonality, holidays and changepoints")
router = APIRouter(prefix="/api/models", tags=["Machine learning models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def silverkite_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
