"""
SQLite store for the React interface (api.py).

An uploaded file is stored once (uploads / uploaded_files / uploaded_data). A transaction (TR1, TR2, ...) is
created when a forecast is run: it is the uploaded data (with its Region / SKU / Type selection) combined with a
forecasting scenario, i.e. the set of models selected. Running the same scenario on the same data again updates
that transaction; a different set of models creates a new one. For each transaction the cleaned series, every
model's metrics, fitted and forecast values, and the dashboard KPIs are kept, so the Dashboard can be reopened
per Transaction ID.
"""
import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "output" / "forecast_app.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS uploads (
    upload_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    data_name    TEXT,                 -- file name without extension
    file_name    TEXT,
    uploaded_at  TEXT,
    row_count    INTEGER,
    columns_json TEXT,
    date_column  TEXT,
    value_column TEXT
);
CREATE TABLE IF NOT EXISTS uploaded_files (
    upload_id  INTEGER PRIMARY KEY REFERENCES uploads(upload_id) ON DELETE CASCADE,
    file_name  TEXT,
    size_bytes INTEGER,
    content    BLOB
);
CREATE TABLE IF NOT EXISTS uploaded_data (
    upload_id INTEGER REFERENCES uploads(upload_id) ON DELETE CASCADE,
    row_num   INTEGER,
    row_json  TEXT,
    PRIMARY KEY (upload_id, row_num)
);
CREATE TABLE IF NOT EXISTS transactions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id   TEXT UNIQUE,
    upload_id        INTEGER REFERENCES uploads(upload_id),
    data_name        TEXT,
    scenario         TEXT,             -- models selected, e.g. "Random Forest, Holt-Winters"
    scenario_key     TEXT,             -- sorted models, used to find the same scenario again
    region           TEXT,
    sku              TEXT,
    type             TEXT,
    features_json    TEXT,
    value_column     TEXT,
    time_freq        TEXT,
    missing_method   TEXT,
    anomaly_strategy TEXT,
    forecast_periods INTEGER,
    models_json      TEXT,             -- model names as returned (e.g. HWMUL for Holt-Winters)
    best_model       TEXT,
    created_at       TEXT,
    updated_at       TEXT
);
CREATE TABLE IF NOT EXISTS cleaned_data (
    transaction_id TEXT REFERENCES transactions(transaction_id) ON DELETE CASCADE,
    date           TEXT,
    value          REAL,
    PRIMARY KEY (transaction_id, date)
);
CREATE TABLE IF NOT EXISTS model_metrics (
    transaction_id  TEXT REFERENCES transactions(transaction_id) ON DELETE CASCADE,
    model           TEXT,
    mae             REAL,
    mape            REAL,
    rmse            REAL,
    r2              REAL,
    remark          TEXT,
    wmape           REAL,
    bias            REAL,
    tracking_signal REAL,
    PRIMARY KEY (transaction_id, model)
);
CREATE TABLE IF NOT EXISTS model_results (
    transaction_id TEXT REFERENCES transactions(transaction_id) ON DELETE CASCADE,
    model          TEXT,
    kind           TEXT,               -- fitted / forecast
    date           TEXT,
    value          REAL,
    PRIMARY KEY (transaction_id, model, kind, date)
);
CREATE TABLE IF NOT EXISTS dashboard_kpis (
    transaction_id TEXT REFERENCES transactions(transaction_id) ON DELETE CASCADE,
    scope          TEXT,               -- 'data' or a model name
    kpi            TEXT,
    value          REAL,
    text_value     TEXT,
    PRIMARY KEY (transaction_id, scope, kpi)
);
"""


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _num(v):
    """SQLite-safe float (NaN / inf become NULL)."""
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else v


def _str(v):
    return None if v is None else str(v)


def scenario_name(models):
    return ", ".join(models)


@contextmanager
def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with _connect() as conn:
        conn.executescript(SCHEMA)


# ---------------------------------------------------------------- writes

def create_upload(file_name, content, raw, info):
    """Store an uploaded file and its rows; returns the upload id."""
    data_name = Path(file_name or "data").stem
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO uploads (data_name, file_name, uploaded_at, row_count, columns_json, date_column,"
            " value_column) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (data_name, file_name, _now(), len(raw), json.dumps([str(c) for c in raw.columns]),
             info["dateColumn"], info["valueColumn"]))
        upload_id = cur.lastrowid
        conn.execute("INSERT INTO uploaded_files VALUES (?, ?, ?, ?)", (upload_id, file_name, len(content), content))
        rows = raw.astype(object).where(raw.notna(), None).to_dict(orient="records")
        conn.executemany("INSERT INTO uploaded_data VALUES (?, ?, ?)",
                         [(upload_id, i, json.dumps(r, default=str)) for i, r in enumerate(rows)])
    return upload_id


def save_transaction(upload_id, selection, settings, scenario_models, series, data_kpis, models, best_model,
                     model_kpis):
    """Create (or update) the transaction for this data + scenario and store its results; returns its id."""
    region, sku, typ = _str(selection.get("region")), _str(selection.get("sku")), _str(selection.get("type"))
    scenario_key = json.dumps(sorted(scenario_models))
    with _connect() as conn:
        found = conn.execute(
            "SELECT transaction_id FROM transactions WHERE upload_id = ? AND scenario_key = ?"
            " AND region IS ? AND sku IS ? AND type IS ?",
            (upload_id, scenario_key, region, sku, typ)).fetchone()
        values = (json.dumps(selection.get("features") or []), settings.get("time_freq"),
                  settings.get("missing_method"), settings.get("anomaly_strategy"), settings.get("periods"),
                  json.dumps([m["model"] for m in models]), best_model, _now())
        if found:
            transaction_id = found["transaction_id"]
            conn.execute(
                "UPDATE transactions SET features_json = ?, time_freq = ?, missing_method = ?, anomaly_strategy = ?,"
                " forecast_periods = ?, models_json = ?, best_model = ?, updated_at = ? WHERE transaction_id = ?",
                values + (transaction_id,))
            for table in ("cleaned_data", "model_metrics", "model_results", "dashboard_kpis"):
                conn.execute(f"DELETE FROM {table} WHERE transaction_id = ?", (transaction_id,))
        else:
            upload = conn.execute("SELECT data_name, value_column FROM uploads WHERE upload_id = ?",
                                  (upload_id,)).fetchone()
            cur = conn.execute(
                "INSERT INTO transactions (upload_id, data_name, scenario, scenario_key, region, sku, type,"
                " value_column, features_json, time_freq, missing_method, anomaly_strategy, forecast_periods,"
                " models_json, best_model, updated_at, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (upload_id, upload["data_name"], scenario_name(scenario_models), scenario_key, region, sku, typ,
                 upload["value_column"]) + values + (_now(),))
            transaction_id = f"TR{cur.lastrowid}"
            conn.execute("UPDATE transactions SET transaction_id = ? WHERE id = ?", (transaction_id, cur.lastrowid))

        conn.executemany("INSERT INTO cleaned_data VALUES (?, ?, ?)",
                         [(transaction_id, p["date"], _num(p["value"])) for p in series])
        _insert_kpis(conn, transaction_id, "data", data_kpis)
        for m in models:
            k = m["metrics"]
            conn.execute("INSERT INTO model_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         (transaction_id, m["model"], _num(k["MAE"]), _num(k["MAPE"]), _num(k["RMSE"]),
                          _num(k["R2"]), k["Remark"], _num(k.get("WMAPE")), _num(k.get("Bias")),
                          _num(k.get("TrackingSignal"))))
            for kind in ("fitted", "forecast"):
                conn.executemany("INSERT OR REPLACE INTO model_results VALUES (?, ?, ?, ?, ?)",
                                 [(transaction_id, m["model"], kind, p["date"], _num(p["value"])) for p in m[kind]])
        for model, kpis in model_kpis.items():
            _insert_kpis(conn, transaction_id, model, kpis)
    return transaction_id


def _insert_kpis(conn, transaction_id, scope, kpis):
    conn.executemany(
        "INSERT OR REPLACE INTO dashboard_kpis VALUES (?, ?, ?, ?, ?)",
        [(transaction_id, scope, name, None if isinstance(v, str) else _num(v), v if isinstance(v, str) else None)
         for name, v in kpis.items()])


# ---------------------------------------------------------------- reads

def _summary(r):
    return {
        "transactionId": r["transaction_id"],
        "dataName": r["data_name"],
        "scenario": r["scenario"],
        "region": r["region"],
        "sku": r["sku"],
        "type": r["type"],
        "valueColumn": r["value_column"],
        "features": json.loads(r["features_json"]) if r["features_json"] else [],
        "timeFreq": r["time_freq"],
        "missingMethod": r["missing_method"],
        "anomalyStrategy": r["anomaly_strategy"],
        "forecastPeriods": r["forecast_periods"],
        "bestModel": r["best_model"],
        "createdAt": r["created_at"],
        "updatedAt": r["updated_at"],
    }


def get_transaction(transaction_id):
    with _connect() as conn:
        r = conn.execute("SELECT * FROM transactions WHERE transaction_id = ?", (transaction_id,)).fetchone()
    return _summary(r) if r else None


def list_transactions():
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM transactions ORDER BY id DESC").fetchall()
    return [_summary(r) for r in rows]


def get_dashboard(transaction_id):
    """Everything the Dashboard needs for one transaction, or None if it does not exist."""
    with _connect() as conn:
        t = conn.execute("SELECT * FROM transactions WHERE transaction_id = ?", (transaction_id,)).fetchone()
        if t is None:
            return None
        series = [{"date": r["date"], "value": r["value"]} for r in conn.execute(
            "SELECT date, value FROM cleaned_data WHERE transaction_id = ? ORDER BY date", (transaction_id,))]
        kpis = {}
        for r in conn.execute("SELECT scope, kpi, value, text_value FROM dashboard_kpis WHERE transaction_id = ?",
                              (transaction_id,)):
            kpis.setdefault(r["scope"], {})[r["kpi"]] = r["text_value"] if r["text_value"] is not None else r["value"]
        metrics = conn.execute("SELECT * FROM model_metrics WHERE transaction_id = ?", (transaction_id,)).fetchall()
        results = conn.execute("SELECT model, kind, date, value FROM model_results WHERE transaction_id = ?"
                               " ORDER BY date", (transaction_id,)).fetchall()

    order = json.loads(t["models_json"]) if t["models_json"] else [m["model"] for m in metrics]
    by_model = {m["model"]: m for m in metrics}
    models = []
    for name in order:
        if name not in by_model:
            continue
        m = by_model[name]
        models.append({
            "model": name,
            "fitted": [{"date": r["date"], "value": r["value"]} for r in results
                       if r["model"] == name and r["kind"] == "fitted"],
            "forecast": [{"date": r["date"], "value": r["value"]} for r in results
                         if r["model"] == name and r["kind"] == "forecast"],
            "metrics": {"MAE": m["mae"], "MAPE": m["mape"], "RMSE": m["rmse"], "R2": m["r2"], "Remark": m["remark"],
                        "WMAPE": m["wmape"], "Bias": m["bias"], "TrackingSignal": m["tracking_signal"]},
        })
    forecast = {"valueColumn": t["value_column"], "actual": series, "models": models,
                "periods": t["forecast_periods"]} if models else None
    return {"transaction": _summary(t), "series": series, "forecast": forecast, "kpis": kpis}
