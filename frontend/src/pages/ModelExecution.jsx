import { useEffect, useRef, useState } from 'react'
import { api } from '../api.js'
import { fmt } from '../components/charts.jsx'
import Icon from '../components/Icon.jsx'
import { Card, CheckList, Empty, ErrorBox, Loading, Ring, Status } from '../components/ui.jsx'

export default function ModelExecution({ sessionId, version, active, onResult, refreshKey, onNext, onBack }) {
  const [options, setOptions] = useState(null)
  const [loadedVersion, setLoadedVersion] = useState(null)
  const [periods, setPeriods] = useState(3)
  const [useSplit, setUseSplit] = useState(true)
  const [testSize, setTestSize] = useState(20)
  const [selected, setSelected] = useState({})
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [running, setRunning] = useState(false)
  const [startedAt, setStartedAt] = useState(null)
  const [elapsed, setElapsed] = useState(0)
  const [lastRun, setLastRun] = useState(null)
  const [error, setError] = useState(null)
  const [progress, setProgress] = useState(null)   // per-model status of the current / last run
  const runIdRef = useRef(null)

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
        setTestSize(res.split.default)
        setSelected((prev) => Object.fromEntries(Object.entries(res.modelGroups).map(
          ([group, models]) => [group, (prev[group] ?? []).filter((m) => models.includes(m))])))
        setLoadedVersion(version)
        setProgress(null)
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

  // While a run is in progress, poll the per-model status so completed models show up one by one
  useEffect(() => {
    if (!running || !sessionId) return
    let cancelled = false
    const poll = () => api.forecastProgress(sessionId)
      .then((p) => { if (!cancelled && p.runId === runIdRef.current) setProgress(p) })
      .catch(() => {})   // transient poll failures are fine; the forecast request reports real errors
    poll()
    const id = setInterval(poll, 1000)
    return () => { cancelled = true; clearInterval(id) }
  }, [running, sessionId])

  const models = Object.values(selected).flat()

  const run = async () => {
    const runId = `${Date.now()}-${Math.random().toString(36).slice(2)}`
    runIdRef.current = runId
    setRunning(true)
    setStartedAt(Date.now())
    setElapsed(0)
    setError(null)
    setProgress({ runId, status: 'running', total: models.length, completed: 0,
      models: models.map((m) => ({ model: m, status: 'queued' })) })
    const t0 = Date.now()
    try {
      setResult(await api.forecast(sessionId, periods, models, splitOk ? testSize : 0, runId))
      setLastRun({ seconds: Math.round((Date.now() - t0) / 1000), models: models.length })
    } catch (e) {
      setError(e.message)
    } finally {
      setRunning(false)
      // One last read so the list shows the final state of every model (done / failed)
      api.forecastProgress(sessionId)
        .then((p) => { if (p.runId === runIdRef.current) setProgress(p) })
        .catch(() => {})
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
  const total = progress?.total || models.length
  const completed = progress?.completed ?? 0
  const ringPct = total ? Math.round((completed / total) * 100) : 0

  // Same rounding as _test_rows() in api.py
  const nObs = options.observations
  const testRows = Math.max(1, Math.floor((nObs * testSize) / 100 + 0.5))
  const trainRows = nObs - testRows
  const splitPossible = nObs - Math.max(1, Math.floor((nObs * options.split.min) / 100 + 0.5)) >= options.split.minTrain
  const splitOk = useSplit && splitPossible && trainRows >= options.split.minTrain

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

          <div className="horizon">
            <h4>Train / Test Split</h4>
            <label className="field checkbox-field">
              <input type="checkbox" checked={useSplit && splitPossible} disabled={running || !splitPossible}
                onChange={(e) => setUseSplit(e.target.checked)} />
              Hold out the most recent periods as a test set
            </label>
            {!splitPossible ? (
              <p className="muted small">
                Only {nObs} periods of history, which is too short to split (training needs at least {options.split.minTrain}).
              </p>
            ) : useSplit && (
              <label className="field">
                <span className="field-label">Test size: <strong>{testSize}%</strong></span>
                <input type="range" min={options.split.min} max={options.split.max} step={5} value={testSize}
                  disabled={running} onChange={(e) => setTestSize(Number(e.target.value))} />
                <span className="range-scale"><span>{options.split.min}%</span><span>{options.split.max}%</span></span>
                <div className="split-bar" aria-hidden="true">
                  <span className="split-train" style={{ flexGrow: Math.max(trainRows, 0) }}>Train {trainRows}</span>
                  <span className="split-test" style={{ flexGrow: testRows }}>Test {testRows}</span>
                </div>
                {trainRows < options.split.minTrain ? (
                  <span className="muted small">Training needs at least {options.split.minTrain} periods. Lower the test size.</span>
                ) : (
                  <span className="muted small">
                    Models train on the first {trainRows} periods and forecast the last {testRows} to measure Test MAPE.
                    The final forecast is then trained on all {nObs} periods, so runs take about twice as long.
                  </span>
                )}
              </label>
            )}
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
              <Ring size={110} stroke={14} value={status === 'done' ? 100 : ringPct}
                spinning={running && completed === 0}
                label={status === 'done' ? '100%' : running ? `${completed}/${total}` : '0%'} />
              <div className="training-info">
                <strong>
                  {status === 'running' && 'Training in progress…'}
                  {status === 'done' && 'Training complete'}
                  {status === 'failed' && 'Training failed'}
                  {status === 'idle' && 'Ready to train'}
                </strong>
                <span>
                  Models: {progress ? `${completed} / ${total} completed` : models.length}
                </span>
                <span>Horizon: {periods} period{periods === 1 ? '' : 's'}</span>
                <span>Split: {splitOk ? `${trainRows} train / ${testRows} test` : 'off (all data)'}</span>
                <span>{running ? `Elapsed: ${elapsed}s` : lastRun ? `Duration: ${lastRun.seconds}s` : 'Duration: –'}</span>
              </div>
            </div>
            {progress?.models?.length > 0 && <ModelProgressList models={progress.models} />}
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

const pctText = (v) => (v === null || v === undefined ? null : `${fmt(v, 2)}%`)

// One row per selected model: queued → training → done (with its MAPE) or failed
function ModelProgressList({ models }) {
  return (
    <ul className="model-progress">
      {models.map((m) => {
        const runs = m.runsTotal > 1 ? ` · run ${Math.min(m.runsDone + 1, m.runsTotal)}/${m.runsTotal}` : ''
        const seconds = m.seconds !== null && m.seconds !== undefined ? `${fmt(m.seconds, 0)}s` : ''
        let meta
        if (m.status === 'done') {
          const score = pctText(m.TestMAPE) ? `Test MAPE ${pctText(m.TestMAPE)}` : pctText(m.MAPE) ? `MAPE ${pctText(m.MAPE)}` : ''
          meta = [score, seconds].filter(Boolean).join(' · ')
        } else if (m.status === 'training') meta = `Training… ${seconds}${runs}`
        else if (m.status === 'failed') meta = 'Failed'
        else meta = 'Queued'
        return (
          <li key={m.model} className={`mp-row ${m.status}`} title={m.error ?? undefined}>
            <span className="mp-icon" aria-hidden="true">
              {m.status === 'done' ? <Icon name="check" size={14} />
                : m.status === 'training' ? <span className="spinner" />
                : m.status === 'failed' ? '✕' : '○'}
            </span>
            <span className="mp-name">
              {m.model}{m.name && m.name !== m.model && <span className="muted"> ({m.name})</span>}
            </span>
            <span className="mp-meta">{meta}</span>
          </li>
        )
      })}
    </ul>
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
