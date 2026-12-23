import { useState } from 'react'
import { api } from '../api.js'
import { fmt } from '../components/charts.jsx'
import Icon from '../components/Icon.jsx'
import { Card, CardTabs, Empty, ErrorBox, Loading } from '../components/ui.jsx'
import { bestModelName } from './ModelEvaluation.jsx'

const TABS = [
  { id: 'drivers', label: 'Demand Drivers' },
  { id: 'lineage', label: 'Model Lineage' },
]
// Forecast periods where the selected models disagree by more than this share of their mean are flagged
const SPREAD_ALERT = 0.25

export default function Explainability({ result, analysis, sessionId, ready, onRun, onNext }) {
  const [tab, setTab] = useState('drivers')

  if (!ready) {
    return (
      <Empty icon="bulb" action={<button className="button primary" onClick={onRun}>Go to Model Execution</button>}>
        Clean the data and run a forecast to explain the results.
      </Empty>
    )
  }

  return (
    <>
      <Card className="tabbed-card">
        <div className="tabbed-head"><CardTabs tabs={TABS} value={tab} onChange={setTab} /></div>
        {tab === 'drivers' && <Drivers analysis={analysis} />}
        {tab === 'lineage' && <Lineage result={result} onRun={onRun} />}
      </Card>

      {result ? <ForecastTable result={result} /> : (
        <Empty icon="rocket" action={<button className="button primary" onClick={onRun}>Go to Model Execution</button>}>
          Run a forecast to see the forecast plan by period.
        </Empty>
      )}

      <div className="actions-end">
        {result && (
          <a className="button primary lg" href={api.forecastDownloadUrl(sessionId)} download="forecast_result.xlsx">
            <Icon name="download" size={16} /> Export Forecast Plan
          </a>
        )}
        <button className="button secondary lg" onClick={onNext}>Result Tracking <Icon name="arrowRight" size={18} /></button>
      </div>
    </>
  )
}

function Drivers({ analysis }) {
  if (analysis.error) return <div className="tab-body"><ErrorBox>{analysis.error}</ErrorBox></div>
  if (!analysis.data) return <div className="tab-body"><Loading>Decomposing the forecast…</Loading></div>

  const { bifurcation, params } = analysis.data
  const parts = [
    { name: 'Level', value: bifurcation.level, note: `α = ${fmt(params.alpha, 3)}` },
    { name: 'Trend', value: bifurcation.trend, note: `β = ${fmt(params.beta, 3)}` },
    { name: 'Seasonality', value: bifurcation.season, note: `γ = ${fmt(params.gamma, 3)}` },
  ]
  const totalAbs = parts.reduce((s, p) => s + Math.abs(p.value ?? 0), 0) || 1

  return (
    <div className="tab-body">
      <h4 className="sub-title">Top Demand Drivers — Holt-Winters forecast of {fmt(bifurcation.forecast, 0)} units</h4>
      <div className="drivers">
        {parts.map((p) => {
          const share = (Math.abs(p.value ?? 0) / totalAbs) * 100
          const up = (p.value ?? 0) >= 0
          return (
            <div className="driver" key={p.name}>
              <span className="driver-name">{p.name}</span>
              <span className="driver-track">
                <span className="driver-fill" style={{ width: `${share}%` }} />
                <span className="driver-pct">{fmt(share, 0)}%</span>
              </span>
              <span className={`driver-delta ${up ? 'good' : 'bad'}`}>{up ? '▲' : '▼'} {fmt(p.value, 0)}</span>
              <span className="driver-note muted">{p.note}</span>
            </div>
          )
        })}
      </div>
      <p className="muted small">
        The next-period forecast splits into level + trend + seasonality. Bars show each component&apos;s share of the
        total absolute contribution; the value shows its signed contribution in units.
      </p>
    </div>
  )
}

function Lineage({ result, onRun }) {
  const t = result?.transaction
  if (!t) {
    return (
      <div className="tab-body">
        <p className="muted">No forecast run yet. <button className="link-button" onClick={onRun}>Run a forecast</button> to record its lineage.</p>
      </div>
    )
  }
  const rows = [
    ['Transaction ID', t.transactionId],
    ['Data file', t.dataName],
    ['Series', [t.region, t.sku, t.type].filter((v) => v !== null && v !== undefined).join(' / ') || '—'],
    ['Target column', t.valueColumn],
    ['Features', t.features?.length ? t.features.join(', ') : 'None (univariate)'],
    ['Frequency', t.timeFreq ?? '—'],
    ['Missing value method', t.missingMethod ?? '—'],
    ['Outlier strategy', t.anomalyStrategy ?? '—'],
    ['Models (scenario)', t.scenario],
    ['Forecast periods', t.forecastPeriods],
    ['Best model', t.bestModel ?? bestModelName(result.models)],
    ['Last run', t.updatedAt ?? t.createdAt],
  ]
  return (
    <div className="tab-body">
      <table className="kv-table wide">
        <tbody>{rows.map(([k, v]) => <tr key={k}><td>{k}</td><td>{v}</td></tr>)}</tbody>
      </table>
    </div>
  )
}

function ForecastTable({ result }) {
  const best = bestModelName(result.models)
  const bestModel = result.models.find((m) => m.model === best)
  const t = result.transaction
  const series = t ? [t.region, t.sku, t.type].filter((v) => v !== null && v !== undefined).join(' / ') : ''

  const rows = bestModel.forecast.map((p, i) => {
    const values = result.models.map((m) => m.forecast[i]?.value).filter((v) => v !== null && v !== undefined)
    const min = Math.min(...values)
    const max = Math.max(...values)
    const mean = values.reduce((a, b) => a + b, 0) / values.length
    const spread = mean ? (max - min) / Math.abs(mean) : 0
    return { date: p.date, value: p.value, min, max, spread, alert: values.length > 1 && spread > SPREAD_ALERT }
  })

  return (
    <Card title={`Forecast Plan${series ? ` — ${series}` : ''}`} icon="table">
      <div className="table-wrap">
        <table className="data-table compact">
          <thead>
            <tr>
              <th>Period</th>
              <th>Forecast ({best})</th>
              {result.models.length > 1 && <><th>Model range</th><th>Spread</th></>}
              {result.models.filter((m) => m.model !== best).map((m) => <th key={m.model}>{m.model}</th>)}
              <th>Alert</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={r.date}>
                <td className="nowrap">{r.date}</td>
                <td className="num"><strong>{fmt(r.value, 1)}</strong></td>
                {result.models.length > 1 && (
                  <>
                    <td className="num">{fmt(r.min, 1)} – {fmt(r.max, 1)}</td>
                    <td className="num">{fmt(r.spread * 100, 1)}%</td>
                  </>
                )}
                {result.models.filter((m) => m.model !== best).map((m) => (
                  <td key={m.model} className="num">{fmt(m.forecast[i]?.value, 1)}</td>
                ))}
                <td>
                  {r.alert
                    ? <span className="alert-icon bad" title="Models disagree by more than 25%"><Icon name="alert" size={18} /></span>
                    : <span className="alert-icon good" title="Models agree"><Icon name="check" size={18} /></span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        Best model by MAPE: <strong>{best}</strong>. An alert marks periods where the selected models disagree by more
        than {SPREAD_ALERT * 100}% of their mean forecast.
      </p>
    </Card>
  )
}
