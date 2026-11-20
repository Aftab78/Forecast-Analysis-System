import { useEffect, useState } from 'react'
import { api } from '../api.js'
import Icon from '../components/Icon.jsx'
import { Card, CheckList, Empty, ErrorBox, Loading, Ring, Status } from '../components/ui.jsx'

export default function ModelExecution({ sessionId, version, active, onResult, refreshKey, onNext, onBack }) {
  const [options, setOptions] = useState(null)
  const [loadedVersion, setLoadedVersion] = useState(null)
  const [periods, setPeriods] = useState(3)
  const [selected, setSelected] = useState({})
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [running, setRunning] = useState(false)
  const [startedAt, setStartedAt] = useState(null)
  const [elapsed, setElapsed] = useState(0)
  const [lastRun, setLastRun] = useState(null)
  const [error, setError] = useState(null)

  // Model suggestions depend on the cleaned data, so reload them when it changes
  useEffect(() => {
    if (!active || !sessionId || !version || version === loadedVersion) return
    let cancelled = false
    setLoading(true)
    setError(null)
    setResult(null)
    setLastRun(null)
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

  // Share the latest result (or its reset) with the evaluation / explainability pages
  useEffect(() => { onResult?.(result) }, [result, onResult])

  useEffect(() => {
    if (!running) return
    const id = setInterval(() => setElapsed(Math.round((Date.now() - startedAt) / 1000)), 1000)
    return () => clearInterval(id)
  }, [running, startedAt])

  const models = Object.values(selected).flat()

  const run = async () => {
    setRunning(true)
    setStartedAt(Date.now())
    setElapsed(0)
    setError(null)
    const t0 = Date.now()
    try {
      setResult(await api.forecast(sessionId, periods, models))
      setLastRun({ seconds: Math.round((Date.now() - t0) / 1000), models: models.length })
    } catch (e) {
      setError(e.message)
    } finally {
      setRunning(false)
    }
  }

  if (!version) {
    return (
      <Empty icon="clean" action={<button className="button primary" onClick={onBack}>Go to Data Cleaning</button>}>
        Clean the data before running forecasting models.
      </Empty>
    )
  }
  if (loading || !options) {
    return error ? <ErrorBox>{error}</ErrorBox> : <Loading>Running model selection algorithm…</Loading>
  }

  const status = running ? 'running' : result ? 'done' : error ? 'failed' : 'idle'

  return (
    <>
      <div className="grid-exec">
        <Card title="Model Configuration" icon="rocket">
          {options.suggested.length > 0 && (
            <div className="alert success">
              <Icon name="check" size={18} />
              <span>
                <strong>Suggested ({options.multivariate ? 'multivariate' : 'univariate'}):</strong>{' '}
                {options.suggested.join(', ')}
              </span>
            </div>
          )}
          <div className="model-groups">
            {Object.entries(options.modelGroups).map(([group, list]) => (
              <div className="model-group" key={group}>
                <h4>{group}</h4>
                <CheckList options={list} value={selected[group] ?? []} highlight={options.suggested} disabled={running}
                  onChange={(v) => setSelected({ ...selected, [group]: v })} />
              </div>
            ))}
          </div>

          <div className="horizon">
            <h4>Forecast Horizon</h4>
            <label className="field">
              <span className="field-label">{options.periods.label}: <strong>{periods}</strong></span>
              <input type="range" min={options.periods.min} max={options.periods.max} value={periods}
                disabled={running} onChange={(e) => setPeriods(Number(e.target.value))} />
              <span className="range-scale"><span>{options.periods.min}</span><span>{options.periods.max}</span></span>
            </label>
          </div>

          <div className="run-row">
            <button className="button primary lg" disabled={running || models.length === 0} onClick={run}>
              {running ? <><span className="spinner light" /> Running…</> : <><Icon name="play" size={16} /> Run Forecast Model</>}
            </button>
            {models.length === 0 && <span className="muted">Select one or more models to run.</span>}
            {running && <span className="muted">Deep learning and Lag-Llama models can take a few minutes.</span>}
          </div>
        </Card>

        <div className="stack">
          <Card title="Training Status" icon="clock">
            <div className="training">
              <Ring size={110} stroke={14} value={status === 'done' ? 100 : 0} spinning={running}
                label={status === 'done' ? '100%' : running ? `${elapsed}s` : '0%'} />
              <div className="training-info">
                <strong>
                  {status === 'running' && 'Training in progress…'}
                  {status === 'done' && 'Training complete'}
                  {status === 'failed' && 'Training failed'}
                  {status === 'idle' && 'Ready to train'}
                </strong>
                <span>Models: {running || !lastRun ? models.length : lastRun.models}</span>
                <span>Horizon: {periods} period{periods === 1 ? '' : 's'}</span>
                <span>{running ? `Elapsed: ${elapsed}s` : lastRun ? `Duration: ${lastRun.seconds}s` : 'Duration: –'}</span>
              </div>
            </div>
          </Card>
          <RecentRuns refreshKey={refreshKey} />
        </div>
      </div>

      {error && <ErrorBox>{error}</ErrorBox>}
      {result && (
        <div className="alert success result-banner">
          <Icon name="check" size={18} />
          <span>
            Forecast complete{result.transaction && <> — saved as <strong>{result.transaction.transactionId}</strong> ({result.transaction.scenario})</>}.
          </span>
          <button className="button primary" onClick={onNext}>View Model Evaluation <Icon name="arrowRight" size={16} /></button>
        </div>
      )}
    </>
  )
}

function RecentRuns({ refreshKey }) {
  const [runs, setRuns] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    let cancelled = false
    api.transactions()
      .then((list) => { if (!cancelled) setRuns(list.slice(0, 5)) })
      .catch((e) => { if (!cancelled) setError(e.message) })
    return () => { cancelled = true }
  }, [refreshKey])

  return (
    <Card title="Recent Runs">
      {error ? <p className="muted small">{error}</p> : !runs ? <Loading>Loading…</Loading> : !runs.length ? (
        <p className="muted">No forecast runs yet.</p>
      ) : (
        <div className="table-wrap">
          <table className="data-table compact">
            <thead><tr><th>Date</th><th>Run</th><th>Best model</th><th>Status</th></tr></thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.transactionId}>
                  <td className="nowrap">{(r.updatedAt ?? r.createdAt ?? '').slice(0, 10)}</td>
                  <td title={`${r.dataName} — ${r.scenario}`}>{r.transactionId}</td>
                  <td>{r.bestModel ?? '–'}</td>
                  <td><Status tone="good">Completed</Status></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  )
}
