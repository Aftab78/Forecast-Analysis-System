"""XGBoost service: gradient-boosted trees on calendar features (multivariate with feature columns)."""
from fastapi import APIRouter

from models.xgboost_model import XGBR_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted = XGBR_Model(periods, inp.end_date, inp.data, inp.value_column, inp.date_column, inp.features)
    return ModelOutput("XGboost Regression", forecast, fitted)


SPEC = ModelSpec(key="XGboost Regression", slug="xgboost", group="Machine Learning", engine="sklearn",
                 multivariate=True, run=run, summary="XGBoost regression on year / month")
router = APIRouter(prefix="/api/models", tags=["Machine learning models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def xgboost_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
