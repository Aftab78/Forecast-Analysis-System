"""Prophet service: back-test-tuned Prophet with optional demand drivers (feature columns)."""
from fastapi import APIRouter

from models.prophet_model import PROPHET_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted = PROPHET_Model(periods, inp.end_date, inp.data, inp.value_column, inp.date_column,
                                        inp.time_freq, value_columns=inp.features)
    return ModelOutput("PROPHET", forecast, fitted)


SPEC = ModelSpec(key="PROPHET", slug="prophet", group="Machine Learning", engine="prophet",
                 multivariate=True, run=run, summary="Prophet with back-test tuning and demand drivers")
router = APIRouter(prefix="/api/models", tags=["Machine learning models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def prophet_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
