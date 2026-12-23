"""Lag-Llama services: zero-shot and fine-tuned foundation-model forecasts."""
from fastapi import APIRouter

from models.lag_llama_model import Lagllama_Model, Lagllama_Model_Tuned
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run_zero_shot(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted, mae, mape, rmse = Lagllama_Model(periods, inp.end_date, inp.data, inp.value_column,
                                                          inp.date_column, inp.time_freq)
    return ModelOutput("Lag-llama", forecast, fitted, (mae, mape, rmse))


def run_tuned(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted, mae, mape, rmse = Lagllama_Model_Tuned(periods, inp.end_date, inp.data, inp.value_column,
                                                                inp.date_column, inp.time_freq)
    return ModelOutput("Lag-llama-Tuned", forecast, fitted, (mae, mape, rmse))


SPEC = ModelSpec(key="Lagllama", slug="lag-llama", group="Transformer", engine="torch",
                 multivariate=False, run=run_zero_shot, summary="Lag-Llama zero-shot forecast")
TUNED_SPEC = ModelSpec(key="Lagllama_Tuned", slug="lag-llama-tuned", group="Transformer", engine="torch",
                       multivariate=False, run=run_tuned, summary="Lag-Llama fine-tuned on the series")
router = APIRouter(prefix="/api/models", tags=["Transformer models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def lag_llama_service(req: ModelServiceRequest):
    return await serve(SPEC, req)


@router.post(f"/{TUNED_SPEC.slug}", response_model=ModelServiceResponse, summary=TUNED_SPEC.summary)
async def lag_llama_tuned_service(req: ModelServiceRequest):
    return await serve(TUNED_SPEC, req)
