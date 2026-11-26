"""TimeGPT service: Nixtla's hosted forecasting foundation model (needs NIXTLA_API_KEY; data is sent to Nixtla); feature columns are sent as past exogenous inputs."""
from fastapi import APIRouter

from models.llm_models import TimeGPT_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, fitted = TimeGPT_Model(periods, inp.data, inp.value_column, inp.time_freq, inp.features)
    return ModelOutput("TimeGPT", forecast, fitted)


SPEC = ModelSpec(key="TimeGPT", slug="timegpt", group="LLM", engine="nixtla-api",
                 multivariate=True, run=run, summary="TimeGPT: Nixtla's hosted forecasting foundation model (needs NIXTLA_API_KEY; data is sent to Nixtla)")
router = APIRouter(prefix="/api/models", tags=["LLM models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def timegpt_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
