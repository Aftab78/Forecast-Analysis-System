"""TCN service: temporal convolutional network with dilated causal convolutions (Nixtla neuralforecast); multivariate with feature columns as past exogenous inputs."""
from fastapi import APIRouter

from models.neural_forecast import TCN_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, fitted = TCN_Model(periods, inp.data, inp.value_column, inp.time_freq, inp.features)
    return ModelOutput("TCN", forecast, fitted)


# engine "torch": serialised with the other PyTorch runs (Lightning seeds are process-global)
SPEC = ModelSpec(key="TCN", slug="tcn", group="Neural Forecast", engine="torch",
                 multivariate=True, run=run, summary="TCN: temporal convolutional network with dilated causal convolutions (Nixtla neuralforecast)")
router = APIRouter(prefix="/api/models", tags=["Neural forecast models (Nixtla)"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def tcn_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
