"""Chronos service: Amazon's pretrained time-series model, zero-shot on CPU, univariate."""
from fastapi import APIRouter

from models.foundation_models import Chronos_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, fitted = Chronos_Model(periods, inp.data, inp.value_column, inp.time_freq)
    return ModelOutput("Chronos", forecast, fitted)


SPEC = ModelSpec(key="Chronos", slug="chronos", group="Transformer", engine="pretrained",
                 multivariate=False, run=run, summary="Chronos-Bolt: Amazon's pretrained time-series model, zero-shot on CPU")
router = APIRouter(prefix="/api/models", tags=["Transformer models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def chronos_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
