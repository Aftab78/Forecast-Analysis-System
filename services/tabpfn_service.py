"""TabPFN-TS service: Prior Labs tabular foundation model for time series, local inference (needs a one-time TABPFN_TOKEN license key), univariate."""
from fastapi import APIRouter

from models.llm_models import TabPFN_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, fitted = TabPFN_Model(periods, inp.data, inp.value_column, inp.time_freq)
    return ModelOutput("TabPFN-TS", forecast, fitted)


SPEC = ModelSpec(key="TabPFN-TS", slug="tabpfn-ts", group="LLM", engine="pretrained",
                 multivariate=False, run=run, summary="TabPFN-TS: Prior Labs tabular foundation model for time series, local (needs TABPFN_TOKEN once)")
router = APIRouter(prefix="/api/models", tags=["LLM models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def tabpfn_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
