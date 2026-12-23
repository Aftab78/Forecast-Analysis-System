"""RNN service: two stacked SimpleRNN layers on sliding windows."""
from fastapi import APIRouter

from models.rnn import RNN_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted = RNN_Model(periods, inp.end_date, inp.data, inp.value_column, inp.date_column)
    return ModelOutput("RNN", forecast, fitted)


SPEC = ModelSpec(key="RNN", slug="rnn", group="Deep Learning", engine="tensorflow",
                 multivariate=False, run=run, summary="Recurrent neural network (SimpleRNN)")
router = APIRouter(prefix="/api/models", tags=["Deep learning models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def rnn_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
