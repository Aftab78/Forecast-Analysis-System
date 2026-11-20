import { useMemo, useState } from 'react'
import {
  Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, Legend, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis,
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

export function bestModelName(models) {
  const scored = models.filter((m) => m.metrics.MAPE !== null && m.metrics.MAPE !== undefined)
  if (!scored.length) return models[0]?.model ?? null
  return scored.reduce((a, b) => (b.metrics.MAPE < a.metrics.MAPE ? b : a)).model
}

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
          <div className="kpi-row">
            <Kpi label="WAPE" sub="Weighted Absolute % Error" value={m.WMAPE === null ? '–' : `${fmt(m.WMAPE, 1)}%`}
              note={<Status tone={wmapeTone(m.WMAPE)}>{m.WMAPE < 15 ? 'Excellent' : m.WMAPE <= 25 ? 'Good' : 'Needs improvement'}</Status>} />
            <Kpi label="RMSE" sub="Root Mean Square Error" value={fmt(m.RMSE)} note={`MAE ${fmt(m.MAE)}`} />
            <Kpi label="Forecast Bias" sub="Σ(F − A) ÷ ΣA" value={signed(m.Bias, '%')}
              note={<Status tone={biasTone(m.Bias)}>{m.Bias > 5 ? 'Over-forecast' : m.Bias < -5 ? 'Under-forecast' : 'Balanced'}</Status>} />
            <Kpi label="MAPE / R²" sub="Mean Abs % Error / fit" value={`${fmt(m.MAPE, 1)}%`}
              note={<>R² {fmt(m.R2)} · <Status tone={remarkTone[m.Remark] ?? 'neutral'}>{m.Remark}</Status></>} />
          </div>
        )}

        {tab === 'accuracy' && <AccuracyTable models={models} focusName={focusName} onFocus={setFocus} sessionId={sessionId} />}
        {tab === 'errors' && <ErrorAnalysis models={models} focus={focus} actual={result.actual} onFocus={setFocus} />}
      </Card>

      {tab === 'performance' && (
        <div className="grid-eval">
          <ComparisonChart result={result} focus={focus} />
          <Card title="Model Comparison Leaderboard">
            <div className="table-wrap">
              <table className="data-table compact">
                <thead><tr><th>Model</th><th>WAPE</th><th>RMSE</th><th>MAPE</th><th>R²</th></tr></thead>
                <tbody>
                  {[...models].sort((a, b) => (a.metrics.MAPE ?? Infinity) - (b.metrics.MAPE ?? Infinity)).map((x) => (
                    <tr key={x.model} className={`clickable ${x.model === focusName ? 'selected' : ''}`} onClick={() => setFocus(x.model)}>
                      <td>{x.model === best && <span className="medal" title="Best MAPE">★</span>}{x.model}</td>
                      <td className="num">{x.metrics.WMAPE === null ? '–' : `${fmt(x.metrics.WMAPE, 1)}%`}</td>
                      <td className="num">{fmt(x.metrics.RMSE)}</td>
                      <td className="num">{fmt(x.metrics.MAPE, 2)}%</td>
                      <td className="num">{fmt(x.metrics.R2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="muted small">Sorted by MAPE. Click a row to inspect that model.</p>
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
    return [...rows.values()].sort((a, b) => a.date.localeCompare(b.date))
  }, [result, focus])

  const lastActual = result.actual[result.actual.length - 1]?.date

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
            {lastActual && <ReferenceLine x={lastActual} stroke="var(--text-muted)" strokeDasharray="3 3" />}
            <Area type="monotone" dataKey="actual" name="Actual Demand" stroke="var(--brand-dark)" strokeWidth={2}
              fill="url(#actualFill)" dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="fitted" name={`${focus.model} (fitted)`} stroke="var(--brand)"
              strokeWidth={1.8} strokeDasharray="6 4" dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="forecast" name={`${focus.model} (forecast)`} stroke="var(--orange)"
              strokeWidth={2.5} dot={{ r: 2 }} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

function AccuracyTable({ models, focusName, onFocus, sessionId }) {
  const valid = (k) => models.map((x) => x.metrics[k]).filter((v) => v !== null && v !== undefined)
  const bestR2 = Math.max(...valid('R2'))
  const bestMape = Math.min(...valid('MAPE'))
  return (
    <div className="tab-body">
      <div className="table-wrap">
        <table className="data-table">
          <thead><tr><th>Model</th><th>MAE</th><th>MAPE</th><th>WAPE</th><th>RMSE</th><th>R²</th><th>Remark</th></tr></thead>
          <tbody>
            {models.map((x) => (
              <tr key={x.model} className={`clickable ${x.model === focusName ? 'selected' : ''}`} onClick={() => onFocus(x.model)}>
                <td>{x.model}</td>
                <td className="num">{fmt(x.metrics.MAE)}</td>
                <td className={`num ${x.metrics.MAPE === bestMape ? 'best' : ''}`}>{fmt(x.metrics.MAPE)}%</td>
                <td className="num">{x.metrics.WMAPE === null ? '–' : `${fmt(x.metrics.WMAPE)}%`}</td>
                <td className="num">{fmt(x.metrics.RMSE)}</td>
                <td className={`num ${x.metrics.R2 === bestR2 ? 'best' : ''}`}>{fmt(x.metrics.R2)}</td>
                <td><Status tone={remarkTone[x.metrics.Remark] ?? 'neutral'}>{x.metrics.Remark}</Status></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">Highlighted: lowest MAPE and highest R². Measured on the fitted (in-sample) period.</p>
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
