"""CNN service: 1-D convolution on sliding windows."""
from fastapi import APIRouter

from models.cnn import CNN_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted = CNN_Model(periods, inp.end_date, inp.data, inp.value_column, inp.date_column)
    return ModelOutput("CNN", forecast, fitted)


SPEC = ModelSpec(key="CNN", slug="cnn", group="Deep Learning", engine="tensorflow",
                 multivariate=False, run=run, summary="1-D convolutional neural network")
router = APIRouter(prefix="/api/models", tags=["Deep learning models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def cnn_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
