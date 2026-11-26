"""Types shared by every model service, and the async runner that keeps training off the event loop."""
import asyncio
import weakref
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from services.common import data_period


@dataclass
class ModelInput:
    """History handed to a model: `data` is indexed by date (index name == `date_column`)."""
    data: pd.DataFrame
    value_column: str
    date_column: str
    features: List[str]
    time_freq: str

    @property
    def y(self) -> pd.Series:
        return self.data[self.value_column]

    @property
    def end_date(self) -> datetime:
        return datetime.strptime(self.data.index[-1].strftime("%d-%m-%Y"), "%d-%m-%Y")

    @property
    def period(self) -> int:
        return data_period(self.time_freq)

    def head(self, n: int) -> "ModelInput":
        """The first `n` rows (training part of a train/test split)."""
        return replace(self, data=self.data.iloc[:n].copy())


@dataclass
class ModelOutput:
    name: str                       # display name, e.g. "HWMUL" for multiplicative Holt-Winters
    forecast: Any
    fitted: Any
    # (MAE, MAPE, RMSE) measured by the model itself on its own hold-out (Lag-Llama); None = computed in-sample
    own_metrics: Optional[Tuple[float, float, float]] = None
    notes: Optional[str] = None     # shown with the model's results (e.g. the Claude agent's model choice and rationale)


@dataclass(frozen=True)
class ModelSpec:
    key: str                         # model name used by the UI / ForecastRequest.models, e.g. "ARIMA"
    slug: str                        # URL path segment: POST /api/models/{slug}
    group: str                       # "Statistics" | "Machine Learning" | "Deep Learning" | "Transformer"
    engine: str                      # runs of the same engine are serialised (see ENGINE_EXCLUSIVE)
    multivariate: bool               # True if the model can use feature columns
    run: Callable[[ModelInput, int], ModelOutput] = field(compare=False)
    summary: str = ""


# TensorFlow seeds are process-global and Lag-Llama temporarily patches torch.load, so two runs on the
# same engine must not overlap. Statistical / ML / Prophet runs are independent and run in parallel.
ENGINE_EXCLUSIVE = {"tensorflow", "torch"}
# asyncio locks belong to one event loop, so keep one set per loop (uvicorn uses a single loop; tests and
# scripts that call asyncio.run() repeatedly get fresh locks instead of "bound to a different event loop")
_engine_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Dict[str, asyncio.Lock]]" = \
    weakref.WeakKeyDictionary()


def _lock(engine: str) -> Optional[asyncio.Lock]:
    if engine not in ENGINE_EXCLUSIVE:
        return None
    locks = _engine_locks.setdefault(asyncio.get_running_loop(), {})
    if engine not in locks:
        locks[engine] = asyncio.Lock()
    return locks[engine]


async def run_model(spec: ModelSpec, inp: ModelInput, periods: int,
                    on_start: Optional[Callable[[], None]] = None) -> ModelOutput:
    """Train + forecast in a worker thread so the event loop keeps serving other requests.
    `on_start` is called when training actually begins (after waiting for the engine lock)."""
    inp = replace(inp, data=inp.data.copy())   # concurrent runs never share a DataFrame
    lock = _lock(spec.engine)
    if lock is None:
        if on_start:
            on_start()
        return await asyncio.to_thread(spec.run, inp, periods)
    async with lock:
        if on_start:
            on_start()
        return await asyncio.to_thread(spec.run, inp, periods)


def as_array(values) -> np.ndarray:
    return np.asarray(values, dtype=float).ravel()


# ---------------------------------------------------------------- request / response schemas

class ModelServiceRequest(BaseModel):
    """Stateless request for one model service: the history is sent inline."""
    data: List[Dict[str, Any]] = Field(
        ..., min_length=3,
        description='History rows, oldest first: {"date": "2024-01-01", "value": 120.5, "<feature>": ...}')
    periods: int = Field(3, ge=1, le=120, description="Number of future periods to forecast")
    features: List[str] = Field([], description="Feature columns in `data` (multivariate models only)")
    timeFreq: Optional[str] = Field(None, description="pandas frequency, e.g. MS, D, W-SUN; inferred if omitted")
    testSize: float = Field(0, ge=0, le=100, description="% of the history held out for Test MAPE (0 = off)")

    model_config = {"json_schema_extra": {"example": {
        "data": [{"date": f"2023-{m:02d}-01", "value": v} for m, v in
                 zip(range(1, 13), [768, 803, 879, 932, 923, 956, 962, 946, 992, 1073, 1077, 1134])],
        "periods": 3, "testSize": 20}}}


class SeriesPoint(BaseModel):
    date: Optional[str]
    value: Optional[float]


class ModelServiceResponse(BaseModel):
    model: str
    forecast: List[SeriesPoint]
    fitted: List[SeriesPoint]
    test: Optional[List[SeriesPoint]] = None
    notes: Optional[str] = None
    metrics: Dict[str, Any]
    split: Optional[Dict[str, Any]] = None
