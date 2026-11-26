"""FastAPI services, one per forecasting model (the models themselves live in the `models` package).

Every model is an async endpoint  POST /api/models/{slug}  that takes the history inline
(see base.ModelServiceRequest) and returns forecast, fitted values and metrics, optionally with a
train/test split. Training runs in a worker thread (base.run_model), so the server keeps answering
other requests; /api/forecast in api.py runs several models concurrently through forecasting.run_forecast.

    base.py         ModelInput / ModelOutput / ModelSpec, request + response schemas, async runner
    common.py       JSON cleaning, period settings, metric helpers
    forecasting.py  concurrent execution, train/test split and scoring shared by all endpoints
    registry.py     SPECS (model name -> spec) and ROUTERS
    *_service.py    one module per model: how to call it + its router
"""
