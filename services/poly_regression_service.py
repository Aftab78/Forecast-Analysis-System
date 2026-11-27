"""Polynomial Regression service: polynomial trend (degree 2 or 3, picked on a hold-out) + seasonal offsets."""
from fastapi import APIRouter

from models.regression import PolyRegression_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted, degree = PolyRegression_Model(periods, inp.data, inp.value_column, inp.period)
    return ModelOutput("Poly Regression", forecast, fitted, notes=f"Polynomial trend of degree {degree}")


SPEC = ModelSpec(key="Poly Regression", slug="poly-regression", group="Regression", engine="sklearn",
                 multivariate=False, run=run,
                 summary="Polynomial Regression: degree 2-3 trend (picked on a hold-out) + seasonal offsets")
router = APIRouter(prefix="/api/models", tags=["Regression models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def poly_regression_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
