"""Holt-Winters service: additive when the series has zero/negative values, multiplicative otherwise."""
from fastapi import APIRouter

from models.holt_winters import Holt_Winters_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    additive = bool((inp.y <= 0).any())
    forecast, fit = Holt_Winters_Model(periods, inp.y, "add" if additive else "mul", inp.period)
    return ModelOutput("HWADD" if additive else "HWMUL", forecast, fit.fittedvalues)


SPEC = ModelSpec(key="Holt-Winters", slug="holt-winters", group="Statistics", engine="statsmodels",
                 multivariate=False, run=run, summary="Triple exponential smoothing (level, trend, season)")
router = APIRouter(prefix="/api/models", tags=["Statistics models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def holt_winters_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
