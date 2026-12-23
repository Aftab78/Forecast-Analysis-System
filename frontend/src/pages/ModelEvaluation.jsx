import { useMemo, useState } from 'react'
import {
  Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, Legend, Line, ReferenceArea, ReferenceLine, ResponsiveContainer,
  Tooltip, XAxis,
  YAxis,
} from 'recharts'
import { api } from '../api.js'
import { fmt } from '../components/charts.jsx'
import Icon from '../components/Icon.jsx'
import { Card, CardTabs, Empty, Kpi, Status } from '../components/ui.jsx'

const TABS = [
  { id: 'performance', label: 'Model Performance' },
  { id: 'accuracy', label: 'Accuracy Metrics' },
  { id: 'errors', label: 'Error Analysis' },
]

const has = (v) => v !== null && v !== undefined

// With a train/test split, rank by Test MAPE (accuracy on unseen data); otherwise by in-sample MAPE
export const rankKey = (models) => (models.some((m) => has(m.metrics.TestMAPE)) ? 'TestMAPE' : 'MAPE')

export function bestModelName(models) {
  const key = rankKey(models)
  const scored = models.filter((m) => has(m.metrics[key]))
  if (!scored.length) return models[0]?.model ?? null
  return scored.reduce((a, b) => (b.metrics[key] < a.metrics[key] ? b : a)).model
}

const pct = (v, digits = 2) => (has(v) ? `${fmt(v, digits)}%` : '–')

// Test error far above train error means the model memorised the training data
const overfitting = (m) => has(m.TrainMAPE) && has(m.TestMAPE) && m.TestMAPE > 1.5 * m.TrainMAPE && m.TestMAPE - m.TrainMAPE > 10

const signed = (v, suffix = '') => (v === null || v === undefined ? '–' : `${v > 0 ? '+' : ''}${fmt(v)}${suffix}`)
const wmapeTone = (v) => (v === null || v === undefined ? 'neutral' : v < 15 ? 'good' : v <= 25 ? 'warn' : 'bad')
const biasTone = (v) => (v === null || v === undefined ? 'neutral' : Math.abs(v) <= 5 ? 'good' : 'bad')
const tsTone = (v) => (v === null || v === undefined ? 'neutral' : Math.abs(v) <= 4 ? 'good' : 'bad')
const remarkTone = { Good: 'good', Satisfactory: 'warn', Unsatisfactory: 'bad' }

export default function ModelEvaluation({ result, sessionId, onRun, onNext }) {
  const [tab, setTab] = useState('performance')
  const [focusChoice, setFocus] = useState(null)

  if (!result) {
    return (
      <Empty icon="target" action={<button className="button primary" onClick={onRun}>Go to Model Execution</button>}>
        Run a forecast on the Model Execution page to evaluate models.
      </Empty>
    )
  }

  const models = result.models
  const best = bestModelName(models)
  const focusName = models.some((m) => m.model === focusChoice) ? focusChoice : best
  const focus = models.find((m) => m.model === focusName)
  const m = focus.metrics
  const split = result.split
  const key = rankKey(models)

  return (
    <>
      <Card className="tabbed-card">
        <div className="tabbed-head">
          <CardTabs tabs={TABS} value={tab} onChange={setTab} />
          <label className="focus-select">
            <span className="field-label">Model</span>
            <select value={focusName} onChange={(e) => setFocus(e.target.value)}>
              {models.map((x) => <option key={x.model} value={x.model}>{x.model}{x.model === best ? ' (best)' : ''}</option>)}
            </select>
          </label>
        </div>

        {tab === 'performance' && (
          <div className={`kpi-row ${split ? 'five' : ''}`}>
            {split && (
              <Kpi label="Train / Test MAPE" sub={`${split.trainRows} train · ${split.testRows} test periods`}
                value={`${pct(m.TrainMAPE, 1)} / ${pct(m.TestMAPE, 1)}`}
                note={!has(m.TestMAPE) ? 'Not available for this model'
                  : overfitting(m) ? <Status tone="bad">Possible overfitting</Status>
                  : <Status tone="good">Generalises well</Status>} />
            )}
            <Kpi label="WAPE" sub="Weighted Absolute % Error" value={m.WMAPE === null ? '–' : `${fmt(m.WMAPE, 1)}%`}
              note={<Status tone={wmapeTone(m.WMAPE)}>{m.WMAPE < 15 ? 'Excellent' : m.WMAPE <= 25 ? 'Good' : 'Needs improvement'}</Status>} />
            <Kpi label="RMSE" sub="Root Mean Square Error" value={fmt(m.RMSE)} note={`MAE ${fmt(m.MAE)}`} />
            <Kpi label="Forecast Bias" sub="Σ(F − A) ÷ ΣA" value={signed(m.Bias, '%')}
              note={<Status tone={biasTone(m.Bias)}>{m.Bias > 5 ? 'Over-forecast' : m.Bias < -5 ? 'Under-forecast' : 'Balanced'}</Status>} />
            <Kpi label="MAPE / R²" sub="Mean Abs % Error / fit" value={`${fmt(m.MAPE, 1)}%`}
              note={<>R² {fmt(m.R2)} · <Status tone={remarkTone[m.Remark] ?? 'neutral'}>{m.Remark}</Status></>} />
          </div>
        )}

        {tab === 'accuracy' && <AccuracyTable models={models} split={split} focusName={focusName} onFocus={setFocus} sessionId={sessionId} />}
        {tab === 'errors' && <ErrorAnalysis models={models} focus={focus} actual={result.actual} onFocus={setFocus} />}
      </Card>

      {tab === 'performance' && (
        <div className="grid-eval">
          <ComparisonChart result={result} focus={focus} />
          <Card title="Model Comparison Leaderboard">
            <div className="table-wrap">
              <table className="data-table compact">
                <thead>
                  <tr>
                    <th>Model</th><th>WAPE</th><th>RMSE</th><th>MAPE</th>
                    {split ? <><th>Train MAPE</th><th>Test MAPE</th></> : <th>R²</th>}
                  </tr>
                </thead>
                <tbody>
                  {[...models].sort((a, b) => (a.metrics[key] ?? Infinity) - (b.metrics[key] ?? Infinity)).map((x) => (
                    <tr key={x.model} className={`clickable ${x.model === focusName ? 'selected' : ''}`} onClick={() => setFocus(x.model)}>
                      <td>{x.model === best && <span className="medal" title={`Best ${key === 'TestMAPE' ? 'Test MAPE' : 'MAPE'}`}>★</span>}{x.model}</td>
                      <td className="num">{pct(x.metrics.WMAPE, 1)}</td>
                      <td className="num">{fmt(x.metrics.RMSE)}</td>
                      <td className="num">{pct(x.metrics.MAPE)}</td>
                      {split ? (
                        <>
                          <td className="num">{pct(x.metrics.TrainMAPE)}</td>
                          <td className="num">{pct(x.metrics.TestMAPE)}</td>
                        </>
                      ) : <td className="num">{fmt(x.metrics.R2)}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="muted small">
              Sorted by {key === 'TestMAPE' ? 'Test MAPE (accuracy on the held-out periods)' : 'MAPE'}. Click a row to inspect that model.
            </p>
          </Card>
        </div>
      )}

      <div className="actions-end">
        <a className="button secondary lg" href={api.forecastDownloadUrl(sessionId)} download="forecast_result.xlsx">
          <Icon name="download" size={16} /> Download Forecast Result
        </a>
        <button className="button primary lg" onClick={onNext}>Explain Results <Icon name="arrowRight" size={18} /></button>
      </div>
    </>
  )
}

function ComparisonChart({ result, focus }) {
  const data = useMemo(() => {
    const rows = new Map()
    const row = (date) => {
      if (!rows.has(date)) rows.set(date, { date })
      return rows.get(date)
    }
    result.actual.forEach((p) => { row(p.date).actual = p.value })
    focus.fitted.forEach((p) => { row(p.date).fitted = p.value })
    const last = result.actual[result.actual.length - 1]
    if (last) row(last.date).forecast = last.value
    focus.forecast.forEach((p) => { row(p.date).forecast = p.value })
    ;(focus.test ?? []).forEach((p) => { row(p.date).test = p.value })
    return [...rows.values()].sort((a, b) => a.date.localeCompare(b.date))
  }, [result, focus])

  const lastActual = result.actual[result.actual.length - 1]?.date
  const testStart = focus.test?.length ? result.split?.testStart : null

  return (
    <Card title="Time-Series Comparison">
      <div style={{ width: '100%', height: 320 }}>
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
            <defs>
              <linearGradient id="actualFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="var(--brand)" stopOpacity={0.22} />
                <stop offset="100%" stopColor="var(--brand)" stopOpacity={0.02} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="4 4" stroke="var(--grid)" vertical={false} />
            <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={28} />
            <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => fmt(v, 0)} domain={['auto', 'auto']} />
            <Tooltip formatter={(v) => fmt(v)} />
            <Legend verticalAlign="top" align="right" wrapperStyle={{ fontSize: 12, paddingBottom: 6 }} />
            {testStart && lastActual && (
              <ReferenceArea x1={testStart} x2={lastActual} fill="var(--orange)" fillOpacity={0.08}
                label={{ value: 'Test', position: 'insideTopLeft', fontSize: 11, fill: 'var(--text-muted)' }} />
            )}
            {lastActual && <ReferenceLine x={lastActual} stroke="var(--text-muted)" strokeDasharray="3 3" />}
            <Area type="monotone" dataKey="actual" name="Actual Demand" stroke="var(--brand-dark)" strokeWidth={2}
              fill="url(#actualFill)" dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="fitted" name={`${focus.model} (fitted)`} stroke="var(--brand)"
              strokeWidth={1.8} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
            {testStart && (
              <Line type="monotone" dataKey="test" name={`${focus.model} (test forecast)`} stroke="var(--red)"
                strokeWidth={2} dot={{ r: 2 }} connectNulls isAnimationActive={false} />
            )}
            <Line type="monotone" dataKey="forecast" name={`${focus.model} (forecast)`} stroke="var(--orange)"
              strokeWidth={2.5} dot={{ r: 2 }} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

function AccuracyTable({ models, split, focusName, onFocus, sessionId }) {
  const valid = (k) => models.map((x) => x.metrics[k]).filter(has)
  const bestR2 = Math.max(...valid('R2'))
  const bestMape = Math.min(...valid('MAPE'))
  const bestTest = Math.min(...valid('TestMAPE'))
  const failed = Object.entries(split?.errors ?? {})
  return (
    <div className="tab-body">
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Model</th><th>MAE</th><th>MAPE</th>
              {split && <><th>Train MAPE</th><th>Test MAPE</th><th>Test MAE</th><th>Test RMSE</th></>}
              <th>WAPE</th><th>RMSE</th><th>R²</th><th>Remark</th>
            </tr>
          </thead>
          <tbody>
            {models.map((x) => (
              <tr key={x.model} className={`clickable ${x.model === focusName ? 'selected' : ''}`} onClick={() => onFocus(x.model)}>
                <td>{x.model}</td>
                <td className="num">{fmt(x.metrics.MAE)}</td>
                <td className={`num ${!split && x.metrics.MAPE === bestMape ? 'best' : ''}`}>{pct(x.metrics.MAPE)}</td>
                {split && (
                  <>
                    <td className="num">{pct(x.metrics.TrainMAPE)}</td>
                    <td className={`num ${x.metrics.TestMAPE === bestTest ? 'best' : ''}`}
                      title={overfitting(x.metrics) ? 'Test error is much higher than train error: possible overfitting' : undefined}>
                      {pct(x.metrics.TestMAPE)}{overfitting(x.metrics) && ' ⚠'}
                    </td>
                    <td className="num">{has(x.metrics.TestMAE) ? fmt(x.metrics.TestMAE) : '–'}</td>
                    <td className="num">{has(x.metrics.TestRMSE) ? fmt(x.metrics.TestRMSE) : '–'}</td>
                  </>
                )}
                <td className="num">{pct(x.metrics.WMAPE)}</td>
                <td className="num">{fmt(x.metrics.RMSE)}</td>
                <td className={`num ${x.metrics.R2 === bestR2 ? 'best' : ''}`}>{fmt(x.metrics.R2)}</td>
                <td><Status tone={remarkTone[x.metrics.Remark] ?? 'neutral'}>{x.metrics.Remark}</Status></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        {split ? (
          <>
            Train MAPE: in-sample fit on the first {split.trainRows} periods. Test MAPE: forecast of the last {split.testRows} held-out
            periods (from {split.testStart?.slice(0, 10)}). MAPE / WAPE / RMSE / R²: in-sample fit of the final model trained on all data.
            Highlighted: lowest Test MAPE and highest R². ⚠ = possible overfitting.
          </>
        ) : 'Highlighted: lowest MAPE and highest R². Measured on the fitted (in-sample) period. Turn on the train/test split in Model Execution to measure accuracy on unseen data.'}
      </p>
      {models.filter((x) => x.notes).map((x) => (
        <p className="model-note small" key={`note-${x.model}`}><strong>{x.model}:</strong> {x.notes}</p>
      ))}
      {failed.length > 0 && (
        <p className="muted small">Test MAPE unavailable for {failed.map(([name, msg]) => `${name} (${msg})`).join('; ')}.</p>
      )}
      <a className="link-inline" href={api.forecastDownloadUrl(sessionId)} download="forecast_result.xlsx">
        <Icon name="download" size={16} /> Download forecast result (.xlsx)
      </a>
    </div>
  )
}

function ErrorAnalysis({ models, focus, actual, onFocus }) {
  const fitted = new Map(focus.fitted.map((p) => [p.date, p.value]))
  const residuals = actual
    .filter((p) => p.value !== null && fitted.get(p.date) !== null && fitted.get(p.date) !== undefined)
    .map((p) => ({ date: p.date, error: p.value - fitted.get(p.date) }))

  return (
    <div className="tab-body grid-2 flush">
      <div>
        <h4 className="sub-title">Residuals — {focus.model} (Actual − Fitted)</h4>
        <div style={{ width: '100%', height: 260 }}>
          <ResponsiveContainer>
            <BarChart data={residuals} margin={{ top: 8, right: 8, bottom: 8, left: 8 }}>
              <CartesianGrid strokeDasharray="4 4" stroke="var(--grid)" vertical={false} />
              <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={28} />
              <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => fmt(v, 0)} />
              <Tooltip formatter={(v) => fmt(v)} />
              <ReferenceLine y={0} stroke="var(--text-muted)" />
              <Bar dataKey="error" name="Residual" isAnimationActive={false}>
                {residuals.map((r) => <Cell key={r.date} fill={r.error >= 0 ? 'var(--brand)' : 'var(--red)'} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div>
        <h4 className="sub-title">Bias &amp; Tracking Signal</h4>
        <div className="table-wrap">
          <table className="data-table compact">
            <thead><tr><th>Model</th><th>Bias %</th><th>Tracking Signal</th></tr></thead>
            <tbody>
              {models.map((x) => (
                <tr key={x.model} className={`clickable ${x.model === focus.model ? 'selected' : ''}`} onClick={() => onFocus(x.model)}>
                  <td>{x.model}</td>
                  <td><Status tone={biasTone(x.metrics.Bias)}>{signed(x.metrics.Bias, '%')}</Status></td>
                  <td><Status tone={tsTone(x.metrics.TrackingSignal)}>{signed(x.metrics.TrackingSignal)}</Status></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted small">Target: Bias between −5% and +5%; Tracking Signal between −4 and +4. Positive bias = over-forecast.</p>
      </div>
    </div>
  )
}
