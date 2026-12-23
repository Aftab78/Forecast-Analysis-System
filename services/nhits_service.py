"""NHITS service: hierarchical-interpolation MLP (Nixtla neuralforecast); multivariate with feature columns as past exogenous inputs."""
from fastapi import APIRouter

from models.neural_forecast import NHITS_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, fitted = NHITS_Model(periods, inp.data, inp.value_column, inp.time_freq, inp.features)
    return ModelOutput("NHITS", forecast, fitted)


# engine "torch": serialised with the other PyTorch runs (Lightning seeds are process-global)
SPEC = ModelSpec(key="NHITS", slug="nhits", group="Neural Forecast", engine="torch",
                 multivariate=True, run=run, summary="NHITS: hierarchical-interpolation MLP (Nixtla neuralforecast)")
router = APIRouter(prefix="/api/models", tags=["Neural forecast models (Nixtla)"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def nhits_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
