"""Live per-model progress of a forecast run, polled by the UI's Training Status card.

All updates happen on the event loop (from the async runner), never from worker threads, so no locking
is needed. A model runs once on the full history and, with a train/test split, once on the training part;
it counts as completed when all of its runs have finished.
"""
import time
from typing import Dict, List, Optional


class ForecastProgress:
    def __init__(self, run_id: Optional[str], models: List[str], runs_per_model: int):
        self.run_id = run_id
        self.status = "running"          # running | done | failed
        self.error: Optional[str] = None
        self.started = time.time()
        self.finished: Optional[float] = None
        self.models: Dict[str, dict] = {
            key: {"model": key, "name": None, "status": "queued", "runsDone": 0, "runsTotal": runs_per_model,
                  "startedAt": None, "finishedAt": None, "MAPE": None, "TestMAPE": None, "error": None}
            for key in models}

    # ---- called by services.forecasting
    def run_started(self, key: str):
        m = self.models.get(key)
        if m and m["status"] == "queued":
            m["status"], m["startedAt"] = "training", time.time()

    def run_finished(self, key: str):
        m = self.models.get(key)
        if m:
            m["runsDone"] += 1

    def model_done(self, key: str, record: Optional[dict] = None, error: Optional[str] = None):
        m = self.models.get(key)
        if not m:
            return
        m["finishedAt"] = time.time()
        m["startedAt"] = m["startedAt"] or m["finishedAt"]
        if error is not None:
            m["status"], m["error"] = "failed", error
        else:
            k = record["metrics"]
            m.update(status="done", name=record["model"], MAPE=k.get("MAPE"), TestMAPE=k.get("TestMAPE"))

    # ---- called by api.py
    def finish(self, error: Optional[str] = None):
        self.status = "failed" if error else "done"
        self.error, self.finished = error, time.time()

    def snapshot(self) -> dict:
        now = time.time()
        models = []
        for m in self.models.values():
            start, end = m["startedAt"], m["finishedAt"]
            seconds = round((end or now) - start, 1) if start else None
            models.append({k: v for k, v in m.items() if k not in ("startedAt", "finishedAt")} | {"seconds": seconds})
        return {
            "runId": self.run_id,
            "status": self.status,
            "error": self.error,
            "elapsed": round((self.finished or now) - self.started, 1),
            "total": len(models),
            "completed": sum(m["status"] in ("done", "failed") for m in models),
            "models": models,
        }
