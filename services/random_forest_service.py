"""Random Forest service: regression on calendar features (multivariate with feature columns)."""
from fastapi import APIRouter

from models.random_forest import RFR_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted = RFR_Model(periods, inp.end_date, inp.data, inp.value_column, inp.date_column, inp.features)
    return ModelOutput("Random Forest", forecast, fitted)


SPEC = ModelSpec(key="Random Forest", slug="random-forest", group="Machine Learning", engine="sklearn",
                 multivariate=True, run=run, summary="Random Forest regression on year / month")
router = APIRouter(prefix="/api/models", tags=["Machine learning models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def random_forest_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
