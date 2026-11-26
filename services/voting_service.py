"""Voting Regression service: average of Gradient Boosting, Random Forest and XGBoost."""
from fastapi import APIRouter

from models.voting import Voting_Model
from services.base import ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec
from services.forecasting import serve


def run(inp: ModelInput, periods: int) -> ModelOutput:
    forecast, _, fitted = Voting_Model(periods, inp.end_date, inp.data, inp.value_column, inp.date_column,
                                       inp.features)
    return ModelOutput("Voting Regression", forecast, fitted)


SPEC = ModelSpec(key="Voting Regression", slug="voting", group="Machine Learning", engine="sklearn",
                 multivariate=True, run=run, summary="Voting ensemble of GB, RF and XGBoost")
router = APIRouter(prefix="/api/models", tags=["Machine learning models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def voting_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
