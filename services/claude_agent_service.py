"""Claude agent service: Claude chooses which forecasting models to use for this series.

The agent sees a statistical profile of the series (length, trend, seasonality, volatility - never the raw values)
and has two tools:
    evaluate_models   runs candidate models on all but the most recent periods and returns their validation MAPE
    submit_forecast   records the chosen model(s) (1-3, averaged with equal weights) and a short rationale
The chosen models are then retrained on the full history to produce the forecast. The rationale is returned as
the model's notes and shown on the Model Evaluation page.

Needs Anthropic credentials (ANTHROPIC_API_KEY, or an `ant auth login` profile). Sent to Anthropic: the profile,
model names and validation scores. Candidates are restricted to models that are safe to call from the agent's
own worker thread (no TensorFlow / Lightning training, which must stay serialised by the engine locks).
"""
import json
import logging

import numpy as np
from fastapi import APIRouter

from models.common import cal_mape
from services.base import (ModelInput, ModelOutput, ModelServiceRequest, ModelServiceResponse, ModelSpec,
                           as_array)
from services.common import MIN_TRAIN_ROWS
from services.forecasting import serve

log = logging.getLogger(__name__)

MODEL = "claude-opus-5-5"
CANDIDATES = ["Holt-Winters", "ARIMA", "SARIMA", "Random Forest", "XGboost Regression", "SV Regression",
              "Voting Regression", "PROPHET", "Chronos", "TimesFM"]
MAX_CHOSEN = 3
MAX_ITERATIONS = 8

SYSTEM = (
    "You are a demand-forecasting analyst choosing models for a single time series in a forecasting app. "
    "Use evaluate_models to measure validation MAPE (lower is better) on the most recent periods, held out from "
    "training. Evaluate the candidates that suit the series profile - a handful is usually enough - then call "
    f"submit_forecast once with 1 to {MAX_CHOSEN} models. Several models are averaged with equal weights, so "
    "combine only models whose scores are close and whose errors are likely to differ. When scores are within "
    "about 2 MAPE points, prefer the simpler model. The rationale is shown to business users: 2-3 plain sentences "
    "that cite the profile and the validation scores."
)


# ---------------------------------------------------------------- series profile (no raw values)

def _profile(inp: ModelInput, val_rows: int, periods: int) -> dict:
    y = inp.y.to_numpy(dtype=float)
    n, season = len(y), inp.period
    mean = float(np.mean(y))
    t = np.arange(n)
    slope, intercept = np.polyfit(t, y, 1)
    linear = slope * t + intercept
    r2 = 1 - np.sum((y - linear) ** 2) / max(np.sum((y - mean) ** 2), 1e-12)
    changes = np.diff(y) / np.where(np.abs(y[:-1]) > 1e-9, np.abs(y[:-1]), np.nan)
    profile = {
        "observations": n,
        "frequency": inp.time_freq,
        "season_length_used_by_seasonal_models": season,
        "forecast_horizon": periods,
        "validation_periods": val_rows,
        "feature_columns": len(inp.features),
        "coefficient_of_variation": round(float(np.std(y) / mean), 3) if mean else None,
        "share_of_zero_periods": round(float(np.mean(y == 0)), 3),
        "trend_per_period_pct_of_mean": round(float(slope / mean * 100), 2) if mean else None,
        "linear_trend_r2": round(float(r2), 3),
        "median_abs_period_change_pct": round(float(np.nanmedian(np.abs(changes)) * 100), 1),
    }
    for lag in sorted({season, 12} - {1}):
        if n > 2 * lag:
            a, b = y[lag:] - mean, y[:-lag] - mean
            profile[f"autocorrelation_lag_{lag}"] = round(float(np.sum(a * b) / np.sum((y - mean) ** 2)), 3)
    if season > 1 and n >= 2 * season:
        profile["last_season_mean_vs_first_season_mean"] = round(float(np.mean(y[-season:]) / np.mean(y[:season])), 3)
    return profile


def _validation_rows(n: int) -> int:
    rows = min(12, max(1, round(n * 0.2)), n - MIN_TRAIN_ROWS)
    if rows < 1:
        raise RuntimeError(f"The Claude agent needs at least {MIN_TRAIN_ROWS + 1} periods of history.")
    return rows


# ---------------------------------------------------------------- agent

_NO_CREDENTIALS = ("The Claude agent needs Anthropic credentials: set ANTHROPIC_API_KEY (or run "
                   "`ant auth login`) and restart the backend.")


def _client():
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("The Claude agent needs the `anthropic` package: pip install anthropic") from e
    try:
        return anthropic, anthropic.Anthropic()
    except anthropic.AnthropicError as e:
        raise RuntimeError(_NO_CREDENTIALS) from e


def _average(outputs):
    forecast = np.mean([as_array(o.forecast) for o in outputs], axis=0)
    fitted = np.mean([as_array(o.fitted) for o in outputs], axis=0)
    return forecast, fitted


def run(inp: ModelInput, periods: int) -> ModelOutput:
    from services.registry import SPECS   # late import: the registry imports this module

    anthropic, client = _client()
    from anthropic import beta_tool

    n = len(inp.data)
    val_rows = _validation_rows(n)
    train = inp.head(n - val_rows)
    actual = inp.y.to_numpy(dtype=float)[-val_rows:]
    candidates = [c for c in CANDIDATES if c in SPECS]
    scores, choice = {}, {}

    def score(name):
        if name not in scores:
            try:
                out = SPECS[name].run(train, val_rows)
                fc = as_array(out.forecast)[:val_rows]
                scores[name] = {"validation_mape": round(float(cal_mape(list(actual), list(fc), len(fc))), 2),
                                "variant": out.name}
            except Exception as e:  # report the failure to the agent instead of aborting the run
                log.warning("Claude agent: %s failed during validation: %s", name, e)
                scores[name] = {"error": str(e)[:300]}
        return scores[name]

    @beta_tool
    def evaluate_models(models: list[str]) -> str:
        """Train candidate models on the history without the validation periods and score their forecast of them.

        Args:
            models: Candidate model names to evaluate (from the list in the task).
        """
        unknown = [m for m in models if m not in candidates]
        result = {m: score(m) for m in models if m in candidates}
        if unknown:
            result["unknown_models"] = {"names": unknown, "valid_names": candidates}
        return json.dumps(result)

    @beta_tool
    def submit_forecast(models: list[str], rationale: str) -> str:
        """Choose the model(s) used for the final forecast. Call once, after evaluating.

        Args:
            models: 1 to 3 evaluated model names; several are averaged with equal weights.
            rationale: 2-3 plain sentences for business users explaining the choice.
        """
        ok = [m for m in dict.fromkeys(models) if "validation_mape" in scores.get(m, {})]
        if not ok or len(ok) > MAX_CHOSEN:
            return json.dumps({"error": f"Choose 1 to {MAX_CHOSEN} models that were evaluated successfully.",
                               "evaluated": {m: s for m, s in scores.items() if "validation_mape" in s}})
        choice.update(models=ok, rationale=rationale.strip())
        return "Recorded. The forecast will be produced with: " + ", ".join(ok)

    task = {"series_profile": _profile(inp, val_rows, periods), "candidate_models": candidates}
    try:
        runner = client.beta.messages.tool_runner(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            tools=[evaluate_models, submit_forecast],
            messages=[{"role": "user", "content": "Choose the forecasting model(s) for this series.\n\n"
                                                  + json.dumps(task, indent=2)}],
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            max_iterations=MAX_ITERATIONS,
        )
        final = runner.until_done()
        if final.stop_reason == "refusal":
            log.warning("Claude agent declined the request (%s)", getattr(final.stop_details, "category", None))
    except anthropic.AuthenticationError as e:
        raise RuntimeError("Anthropic rejected the API key: check ANTHROPIC_API_KEY.") from e
    except anthropic.RateLimitError as e:
        raise RuntimeError("Anthropic rate limit reached; try the Claude agent again shortly.") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError("Could not reach the Anthropic API (network error).") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Anthropic API error {e.status_code}: {e.message}") from e
    except TypeError as e:   # raised by the SDK on the first request when no credentials can be resolved
        if "authentication" in str(e).lower():
            raise RuntimeError(_NO_CREDENTIALS) from e
        raise

    if not choice:   # the agent stopped without choosing: fall back to the best validated model
        valid = {m: s["validation_mape"] for m, s in scores.items() if "validation_mape" in s}
        if not valid:
            valid = {m: s["validation_mape"] for m in candidates if "validation_mape" in (s := score(m))}
        if not valid:
            raise RuntimeError("No candidate model could be validated on this series.")
        best = min(valid, key=valid.get)
        choice.update(models=[best], fallback=True,
                      rationale=f"The agent did not submit a choice, so the model with the lowest validation MAPE "
                                f"on the last {val_rows} periods is used: {best} ({valid[best]:.1f}%).")

    outputs = [SPECS[m].run(inp, periods) for m in choice["models"]]
    forecast, fitted = _average(outputs)
    if choice.get("fallback"):
        notes = choice["rationale"]
    else:
        detail = ", ".join(f"{m} ({scores[m]['validation_mape']:.1f}%)" for m in choice["models"])
        notes = f"Chose {detail} validation MAPE on the last {val_rows} periods. {choice['rationale']}"
    return ModelOutput("Claude_Agent", np.round(forecast, 3), fitted, notes=notes)


SPEC = ModelSpec(key="Claude_Agent", slug="claude-agent", group="LLM", engine="anthropic",
                 multivariate=True, run=run,
                 summary="Claude agent: validates candidate models and picks / averages the best (Anthropic API)")
router = APIRouter(prefix="/api/models", tags=["LLM models"])


@router.post(f"/{SPEC.slug}", response_model=ModelServiceResponse, summary=SPEC.summary)
async def claude_agent_service(req: ModelServiceRequest):
    return await serve(SPEC, req)
