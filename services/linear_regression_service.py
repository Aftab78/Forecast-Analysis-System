"""Linear Regression service: straight-line trend + seasonal offsets, univariate."""
from fastapi import APIRouter

from models.regression import LinearRegression_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted = LinearRegression_Model(periods, inp.data, inp.value_column, inp.period)
    return ModelOutput("Linear Regression", forecast, fitted)


SPEC = ModelSpec(key="Linear Regression", slug="linear-regression", group="Regression", engine="sklearn",
                 multivariate=False, run=run, summary="Linear Regression: straight-line trend + seasonal offsets")
router = APIRouter(prefix="/api/models", tags=["Regression models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def linear_regression_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
