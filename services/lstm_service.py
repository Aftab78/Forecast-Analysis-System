"""LSTM service: single tanh LSTM layer (multivariate with feature columns)."""
from fastapi import APIRouter

from models.lstm import LSTM_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted = LSTM_Model(periods, inp.end_date, inp.data, inp.value_column, inp.date_column, inp.features)
    return ModelOutput("LSTM", forecast, fitted)


SPEC = ModelSpec(key="LSTM", slug="lstm", group="Deep Learning", engine="tensorflow",
                 multivariate=True, run=run, summary="Long short-term memory network")
router = APIRouter(prefix="/api/models", tags=["Deep learning models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def lstm_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
