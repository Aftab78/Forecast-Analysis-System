"""StemGNN service: spectral temporal graph neural network (Nixtla neuralforecast), univariate."""
from fastapi import APIRouter

from models.neural_forecast import StemGNN_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, fitted = StemGNN_Model(periods, inp.data, inp.value_column, inp.time_freq)
    return ModelOutput("StemGNN", forecast, fitted)


# engine "torch": serialised with the other PyTorch runs (Lightning seeds are process-global)
SPEC = ModelSpec(key="StemGNN", slug="stemgnn", group="Neural Forecast", engine="torch",
                 multivariate=False, run=run, summary="StemGNN: spectral temporal graph neural network (Nixtla neuralforecast)")
router = APIRouter(prefix="/api/models", tags=["Neural forecast models (Nixtla)"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def stemgnn_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
