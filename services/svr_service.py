"""Support Vector Regression service: RBF kernel tuned by grid search."""
from fastapi import APIRouter

from models.svr import SVR_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted = SVR_Model(periods, inp.end_date, inp.data, inp.value_column, inp.date_column)
    return ModelOutput("SV Regression", forecast, fitted)


SPEC = ModelSpec(key="SV Regression", slug="svr", group="Machine Learning", engine="sklearn",
                 multivariate=False, run=run, summary="Support Vector Regression (grid-searched RBF)")
router = APIRouter(prefix="/api/models", tags=["Machine learning models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def svr_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
