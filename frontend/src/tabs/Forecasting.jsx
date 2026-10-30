import { useEffect, useMemo, useState } from 'react'
import { api } from '../api.js'
import ChipSelect from '../components/ChipSelect.jsx'
import { fmt, palette, TimeLineChart } from '../components/charts.jsx'

export default function Forecasting({ sessionId, version, active, onResult }) {
  const [options, setOptions] = useState(null)
  const [loadedVersion, setLoadedVersion] = useState(null)
  const [periods, setPeriods] = useState(3)
  const [selected, setSelected] = useState({})
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState(null)

  // Model suggestions depend on the cleaned data, so reload them when it changes
  useEffect(() => {
    if (!active || !sessionId || !version || version === loadedVersion) return
    let cancelled = false
    setLoading(true)
    setError(null)
    setResult(null)
    api.forecastOptions(sessionId)
      .then((res) => {
        if (cancelled) return
        setOptions(res)
        setPeriods(res.periods.default)
        setSelected((prev) => Object.fromEntries(Object.entries(res.modelGroups).map(
          ([group, models]) => [group, (prev[group] ?? []).filter((m) => models.includes(m))])))
        setLoadedVersion(version)
      })
      .catch((e) => { if (!cancelled) setError(e.message) })
      .finally(() => { if (!cancelled) setLoading(false) })
    return () => { cancelled = true }
  }, [active, sessionId, version, loadedVersion])

  // Share the latest result (or its reset) with the Dashboard tab
  useEffect(() => { onResult?.(result) }, [result, onResult])

  const models = Object.values(selected).flat()

  const run = async () => {
    setRunning(true)
    setError(null)
    try {
      setResult(await api.forecast(sessionId, periods, models))
    } catch (e) {
      setError(e.message)
    } finally {
      setRunning(false)
    }
  }

  if (!version) return <div className="alert info">📂 Please clean data in the 'Anomaly Handling' tab.</div>
  if (loading || !options) {
    return error
      ? <div className="alert error">⚠️ {error}</div>
      : <div className="loading"><span className="spinner" /> Running model selection algorithm…</div>
  }

  return (
    <>
      {options.suggested.length > 0 && (
        <div className="alert success">
          <strong>✔️ Suggested Models ({options.multivariate ? 'Multivariate' : 'Univariate'}):</strong>{' '}
          {options.suggested.join(', ')} <span className="muted">(Based on model selection algorithm)</span>
        </div>
      )}

      <div className="forecast-controls">
        <label className="field">
          <span className="field-label">{options.periods.label}: <strong>{periods}</strong></span>
          <input type="range" min={options.periods.min} max={options.periods.max} value={periods}
            disabled={running} onChange={(e) => setPeriods(Number(e.target.value))} />
          <span className="range-scale"><span>{options.periods.min}</span><span>{options.periods.max}</span></span>
        </label>
        {Object.entries(options.modelGroups).map(([group, list]) => (
          <div className="field" key={group}>
            <span className="field-label">{group}</span>
            <ChipSelect options={list} value={selected[group] ?? []} highlight={options.suggested} disabled={running}
              onChange={(v) => setSelected({ ...selected, [group]: v })} />
          </div>
        ))}
      </div>

      <div className="run-row">
        <button className="button primary" disabled={running || models.length === 0} onClick={run}>
          {running ? <><span className="spinner light" /> Executing {models.join(', ')}…</> : '▶ Run Forecast'}
        </button>
        {models.length === 0 && <span className="muted">Select one or more models to run.</span>}
        {running && <span className="muted">Deep learning and Lag-Llama models can take a few minutes.</span>}
      </div>

      {error && <div className="alert error">⚠️ {error}</div>}
      {result && <ForecastResult result={result} sessionId={sessionId} />}
    </>
  )
}

function ForecastResult({ result, sessionId }) {
  const colors = palette(result.models.length)

  // Merge actual, fitted and forecast series into one row per date for the chart
  const chartData = useMemo(() => {
    const rows = new Map()
    const row = (date) => {
      if (!rows.has(date)) rows.set(date, { date })
      return rows.get(date)
    }
    result.actual.forEach((p) => { row(p.date).actual = p.value })
    result.models.forEach((m, i) => {
      m.fitted.forEach((p) => { row(p.date)[`fit_${i}`] = p.value })
      m.forecast.forEach((p) => { row(p.date)[`fc_${i}`] = p.value })
    })
    return [...rows.values()].sort((a, b) => a.date.localeCompare(b.date))
  }, [result])

  const lines = [
    { key: 'actual', name: 'Actual', color: 'var(--text)', width: 2.5 },
    ...result.models.flatMap((m, i) => [
      { key: `fit_${i}`, name: `${m.model} (Fitted)`, color: colors[i], width: 1.5 },
      { key: `fc_${i}`, name: `${m.model} (Forecast)`, color: colors[i], width: 2.5, dashed: true },
    ]),
  ]

  const r2Values = result.models.map((m) => m.metrics.R2).filter((v) => v !== null)
  const mapeValues = result.models.map((m) => m.metrics.MAPE).filter((v) => v !== null)
  const bestR2 = Math.max(...r2Values)
  const bestMape = Math.min(...mapeValues)

  const t = result.transaction

  return (
    <>
      {t && (
        <div className="alert success">
          💾 Saved as <strong>{t.transactionId}</strong> — {t.dataName} — {t.scenario}. Open the Dashboard tab to view it.
        </div>
      )}
      <h3 className="section-title">📈 Forecast Visualization and Performance Metrics for Selected Models</h3>
      <div className="grid-2 forecast-grid">
        <TimeLineChart title="Visualization Time Series Forecasting" data={chartData} lines={lines}
          yLabel={result.valueColumn} height={420} />
        <div className="card">
          <h3 className="card-title">Performance Metrics</h3>
          <div className="table-wrap">
            <table className="data-table metrics-table">
              <thead>
                <tr><th>Model</th><th>MAE</th><th>MAPE</th><th>RMSE</th><th>R²</th><th>Remark</th></tr>
              </thead>
              <tbody>
                {result.models.map((m) => (
                  <tr key={m.model}>
                    <td>{m.model}</td>
                    <td className="num">{fmt(m.metrics.MAE)}</td>
                    <td className={`num ${m.metrics.MAPE === bestMape ? 'best-mape' : ''}`}>{fmt(m.metrics.MAPE)}%</td>
                    <td className="num">{fmt(m.metrics.RMSE)}</td>
                    <td className={`num ${m.metrics.R2 === bestR2 ? 'best-r2' : ''}`}>{fmt(m.metrics.R2)}</td>
                    <td><span className={`remark ${m.metrics.Remark.toLowerCase()}`}>{m.metrics.Remark}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="legend-note">
            <span className="swatch best-mape" /> Lowest MAPE <span className="swatch best-r2" /> Highest R²
          </p>
          <a className="button primary" href={api.forecastDownloadUrl(sessionId)} download="forecast_result.xlsx">
            📥 Download Forecast Result
          </a>
        </div>
      </div>
    </>
  )
}
