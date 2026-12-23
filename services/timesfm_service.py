"""TimesFM service: Google's pretrained time-series foundation model, zero-shot on CPU, univariate."""
from fastapi import APIRouter

from models.foundation_models import TimesFM_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, fitted = TimesFM_Model(periods, inp.data, inp.value_column, inp.time_freq)
    return ModelOutput("TimesFM", forecast, fitted)


SPEC = ModelSpec(key="TimesFM", slug="timesfm", group="Transformer", engine="pretrained",
                 multivariate=False, run=run, summary="TimesFM 2.5: Google's pretrained time-series foundation model, zero-shot on CPU")
router = APIRouter(prefix="/api/models", tags=["Transformer models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def timesfm_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
