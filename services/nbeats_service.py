"""NBEATS service: basis-expansion MLP with trend + seasonality stacks (Nixtla neuralforecast), univariate."""
from fastapi import APIRouter

from models.neural_forecast import NBEATS_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, fitted = NBEATS_Model(periods, inp.data, inp.value_column, inp.time_freq)
    return ModelOutput("NBEATS", forecast, fitted)


# engine "torch": serialised with the other PyTorch runs (Lightning seeds are process-global)
SPEC = ModelSpec(key="NBEATS", slug="nbeats", group="Neural Forecast", engine="torch",
                 multivariate=False, run=run, summary="NBEATS: basis-expansion MLP with trend + seasonality stacks (Nixtla neuralforecast)")
router = APIRouter(prefix="/api/models", tags=["Neural forecast models (Nixtla)"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def nbeats_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
