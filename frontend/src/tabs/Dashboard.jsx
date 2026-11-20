import { useEffect, useMemo, useState } from 'react'
import {
  Bar, BarChart, Brush, CartesianGrid, Legend, Line, LineChart, ReferenceArea, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api } from '../api.js'
import ChipSelect from '../components/ChipSelect.jsx'
import { fmt, palette } from '../components/charts.jsx'

const RANGES = [
  { label: 'All history', value: 0 },
  { label: 'Last 12 points', value: 12 },
  { label: 'Last 24 points', value: 24 },
  { label: 'Last 36 points', value: 36 },
]
const ROLLING = [0, 3, 6, 12]
const METRICS = ['MAPE', 'WMAPE', 'MAE', 'RMSE', 'R2', 'Bias', 'TrackingSignal']
const METRIC_LABELS = {
  MAPE: 'MAPE (%)', WMAPE: 'WMAPE (%)', MAE: 'MAE', RMSE: 'RMSE', R2: 'R²', Bias: 'Bias (%)', TrackingSignal: 'Tracking Signal',
}
const HIGHER_IS_BETTER = { R2: true }
const CLOSEST_TO_ZERO = { Bias: true, TrackingSignal: true }

// Status bands; `tone` maps to the existing remark colours (good / satisfactory / unsatisfactory)
function wmapeStatus(v) {
  if (v === null || v === undefined) return null
  if (v < 15) return { label: 'Excellent', tone: 'good' }
  if (v <= 25) return { label: 'Good', tone: 'satisfactory' }
  return { label: 'Needs improvement', tone: 'unsatisfactory' }
}
function biasStatus(v) {
  if (v === null || v === undefined) return null
  if (v > 5) return { label: 'Over-forecast', tone: 'unsatisfactory' }
  if (v < -5) return { label: 'Under-forecast', tone: 'unsatisfactory' }
  return { label: 'Balanced', tone: 'good' }
}
function trackingStatus(v) {
  if (v === null || v === undefined) return null
  // TS = Σ(A − F) / MAD, so a positive signal means actuals keep beating the forecast
  if (v > 4) return { label: 'Out of control — under-forecasting', tone: 'unsatisfactory' }
  if (v < -4) return { label: 'Out of control — over-forecasting', tone: 'unsatisfactory' }
  return { label: 'In control', tone: 'good' }
}

const SCORECARD = [
  { key: 'WMAPE', name: 'WMAPE (Weighted MAPE)', use: 'Prefer for demand forecasting in supply-chain',
    threshold: '<15% Excellent, 15–25% Good', status: wmapeStatus, suffix: '%' },
  { key: 'Bias', name: 'Forecast Bias (%)', use: 'Indicates consistent over-forecast or under-forecast',
    threshold: 'Between −5% and +5%', status: biasStatus, suffix: '%' },
  { key: 'TrackingSignal', name: 'Tracking Signal (TS)', use: 'Forecast monitoring, alerting & detects bias over time',
    threshold: 'Between −4 and +4', status: trackingStatus, suffix: '' },
]

const tooltipStyle = {
  contentStyle: { background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 6, fontSize: 12 },
  labelStyle: { color: 'var(--text)', fontWeight: 600 },
}

function bestModel(forecast) {
  if (!forecast?.models.length) return null
  const scored = forecast.models.filter((m) => m.metrics.MAPE !== null)
  if (!scored.length) return forecast.models[0].model
  return scored.reduce((a, b) => (b.metrics.MAPE < a.metrics.MAPE ? b : a)).model
}

const pctChange = (now, before) => (before ? ((now - before) / Math.abs(before)) * 100 : null)
const sum = (values) => values.reduce((a, b) => a + b, 0)

// Transactions are labelled by data file name (no extension) and forecasting scenario (models selected)
const transactionLabel = (tr) => `${tr.transactionId} — ${tr.dataName} — ${tr.scenario}`

// Dashboard tab: pick a Transaction ID and show what the SQLite store holds for it
export default function Dashboard({ currentTransactionId, refreshKey, onOpenForecasting }) {
  const [transactions, setTransactions] = useState(null)
  const [selected, setSelected] = useState(null)
  const [stored, setStored] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  // Follow the transaction created or updated by the latest forecast run
  useEffect(() => { if (currentTransactionId) setSelected(currentTransactionId) }, [currentTransactionId])

  useEffect(() => {
    let cancelled = false
    api.transactions()
      .then((list) => {
        if (cancelled) return
        setTransactions(list)
        setSelected((s) => s ?? list[0]?.transactionId ?? null)
      })
      .catch((e) => { if (!cancelled) setError(e.message) })
    return () => { cancelled = true }
  }, [refreshKey, currentTransactionId])

  useEffect(() => {
    if (!selected) return
    let cancelled = false
    setLoading(true)
    setError(null)
    api.transactionDashboard(selected)
      .then((res) => { if (!cancelled) setStored(res) })
      .catch((e) => { if (!cancelled) { setError(e.message); setStored(null) } })
      .finally(() => { if (!cancelled) setLoading(false) })
    return () => { cancelled = true }
  }, [selected, refreshKey])

  if (transactions === null) {
    return error ? <div className="alert error">⚠️ {error}</div> : <div className="loading"><span className="spinner" /> Loading transactions…</div>
  }
  if (!transactions.length) {
    return (
      <div className="alert info">
        📂 No transactions yet. A transaction is created from the uploaded data and the forecasting scenario
        (models selected) when you run a forecast in the{' '}
        <button className="link-button" onClick={onOpenForecasting}>Model Execution</button> page.
      </div>
    )
  }

  const t = stored?.transaction
  const details = t && [
    [t.region, t.sku, t.type].filter((v) => v !== null).join(' / '),
    t.forecastPeriods && `${t.forecastPeriods} forecast periods`,
    t.updatedAt && `run ${t.updatedAt}`,
  ].filter(Boolean).join(' · ')

  return (
    <>
      <div className="dashboard-header">
        <label className="field transaction-select">
          <span className="field-label">Forecast run (transaction)</span>
          <select value={selected ?? ''} onChange={(e) => setSelected(e.target.value)}>
            {transactions.map((tr) => (
              <option key={tr.transactionId} value={tr.transactionId}>{transactionLabel(tr)}</option>
            ))}
          </select>
        </label>
        {loading && <span className="busy-indicator"><span className="spinner" /> Loading {selected}…</span>}
      </div>

      {error && <div className="alert error">⚠️ {error}</div>}

      {t && (
        <div className="transaction-info">
          <span className="pill tr-id">{t.transactionId}</span>
          <span className="pill">📄 {t.dataName}</span>
          <span className="pill">🧪 {t.scenario}</span>
          {details && <span className="muted small transaction-details">{details}</span>}
        </div>
      )}

      {stored && (
        stored.series.length
          ? <DashboardView key={selected} series={stored.series} valueColumn={t.valueColumn} forecast={stored.forecast}
              onOpenForecasting={selected === currentTransactionId ? onOpenForecasting : null} />
          : <div className="alert info">🧹 No cleaned data was stored for this transaction.</div>
      )}
    </>
  )
}

function DashboardView({ series, valueColumn, forecast, onOpenForecasting }) {
  const [range, setRange] = useState(0)
  const [rolling, setRolling] = useState(0)
  const [showMean, setShowMean] = useState(true)
  // null = default: every model shown, focus on the best one
  const [shownChoice, setShownModels] = useState(null)
  const [focusChoice, setFocusModel] = useState(null)

  const models = forecast?.models ?? []
  const colors = useMemo(() => palette(models.length), [models.length])
  const best = useMemo(() => bestModel(forecast), [forecast])
  const shownModels = useMemo(
    () => shownChoice ?? (forecast?.models ?? []).map((m) => m.model), [shownChoice, forecast])
  const focusModel = models.some((m) => m.model === focusChoice) ? focusChoice : best

  // A new forecast run goes back to the defaults
  useEffect(() => {
    setShownModels(null)
    setFocusModel(null)
  }, [forecast])

  const points = useMemo(() => (series ?? []).filter((p) => p.value !== null), [series])
  const visible = useMemo(() => (range ? points.slice(-range) : points), [points, range])
  const startDate = visible[0]?.date

  // ---- data plot rows (rolling mean computed on the full history, then windowed)
  const dataRows = useMemo(() => {
    const rows = points.map((p, i) => {
      const row = { date: p.date, actual: p.value }
      if (rolling && i >= rolling - 1) row.rolling = sum(points.slice(i - rolling + 1, i + 1).map((q) => q.value)) / rolling
      return row
    })
    return range ? rows.slice(-range) : rows
  }, [points, rolling, range])

  // ---- fitted plot rows
  const fittedRows = useMemo(() => {
    const rows = new Map(visible.map((p) => [p.date, { date: p.date, actual: p.value }]))
    models.forEach((m, i) => {
      if (!shownModels.includes(m.model)) return
      m.fitted.forEach((p) => { if (rows.has(p.date)) rows.get(p.date)[`m${i}`] = p.value })
    })
    return [...rows.values()]
  }, [visible, models, shownModels])

  // ---- forecast rows: windowed history + each model's forecast, joined at the last actual point
  const forecastRows = useMemo(() => {
    if (!models.length || !visible.length) return []
    const rows = new Map(visible.map((p) => [p.date, { date: p.date, actual: p.value }]))
    const last = visible[visible.length - 1]
    models.forEach((m, i) => {
      if (!shownModels.includes(m.model)) return
      rows.get(last.date)[`m${i}`] = last.value
      m.forecast.forEach((p) => {
        if (!rows.has(p.date)) rows.set(p.date, { date: p.date })
        rows.get(p.date)[`m${i}`] = p.value
      })
    })
    return [...rows.values()].sort((a, b) => a.date.localeCompare(b.date))
  }, [visible, models, shownModels])

  if (!points.length) return <div className="alert info">No data points to display.</div>

  // ---- KPIs
  const values = visible.map((p) => p.value)
  const total = sum(values)
  const mean = total / values.length
  const latest = values[values.length - 1]
  const previous = values[values.length - 2]
  const peak = visible.reduce((a, b) => (b.value > a.value ? b : a))
  const latestChange = pctChange(latest, previous)

  const focus = models.find((m) => m.model === focusModel)
  const horizon = focus?.forecast.length ?? 0
  const forecastTotal = focus ? sum(focus.forecast.map((p) => p.value ?? 0)) : null
  const priorTotal = horizon ? sum(points.slice(-horizon).map((p) => p.value)) : null
  const forecastChange = focus ? pctChange(forecastTotal, priorTotal) : null

  const lastActualDate = points[points.length - 1].date
  const lastForecastDate = forecastRows[forecastRows.length - 1]?.date

  // One group per metric, one bar per model. Metrics have different units, so bar heights are
  // relative to the largest |value| of that metric; labels and tooltips show the real values.
  const metricRows = METRICS.map((metric) => {
    const raw = models.map((m) => m.metrics[metric] ?? null)
    const valid = raw.filter((v) => v !== null)
    const maxAbs = Math.max(...valid.map(Math.abs), 0) || 1
    let best = null
    if (valid.length && CLOSEST_TO_ZERO[metric]) best = valid.reduce((a, b) => (Math.abs(b) < Math.abs(a) ? b : a))
    else if (valid.length) best = (HIGHER_IS_BETTER[metric] ? Math.max : Math.min)(...valid)
    const row = { metric: METRIC_LABELS[metric] }
    raw.forEach((v, i) => {
      row[`m${i}`] = v === null ? null : (v / maxAbs) * 100
      row[`raw${i}`] = v
      row[`best${i}`] = v !== null && v === best
    })
    return row
  })

  const modelLines = models
    .map((m, i) => ({ key: `m${i}`, name: m.model, color: colors[i], model: m.model }))
    .filter((l) => shownModels.includes(l.model))
    .map((l) => ({ ...l, width: l.model === focusModel ? 3 : 1.5 }))

  return (
    <>
      <div className="dashboard-controls card">
        <label className="field">
          <span className="field-label">Time window</span>
          <select value={range} onChange={(e) => setRange(Number(e.target.value))}>
            {RANGES.map((r) => <option key={r.value} value={r.value}>{r.label}</option>)}
          </select>
        </label>
        <label className="field">
          <span className="field-label">Rolling average</span>
          <select value={rolling} onChange={(e) => setRolling(Number(e.target.value))}>
            {ROLLING.map((r) => <option key={r} value={r}>{r ? `${r} points` : 'Off'}</option>)}
          </select>
        </label>
        <label className="field checkbox-field">
          <input type="checkbox" checked={showMean} onChange={(e) => setShowMean(e.target.checked)} />
          <span>Show mean line</span>
        </label>
        {models.length > 0 && (
          <label className="field">
            <span className="field-label">Focus model (KPIs)</span>
            <select value={focusModel ?? ''} onChange={(e) => setFocusModel(e.target.value)}>
              {models.map((m) => <option key={m.model} value={m.model}>{m.model}{m.model === best ? ' (best MAPE)' : ''}</option>)}
            </select>
          </label>
        )}
        {models.length > 0 && (
          <div className="field dashboard-models">
            <span className="field-label">Models shown on charts</span>
            <ChipSelect options={models.map((m) => m.model)} value={shownModels} onChange={setShownModels} highlight={best ? [best] : []} />
          </div>
        )}
      </div>

      <div className="kpi-grid">
        <Kpi label="Observations" value={values.length} note={`${visible[0].date} → ${lastActualDate}`} />
        <Kpi label={`Total ${valueColumn}`} value={fmt(total, 0)} />
        <Kpi label="Average" value={fmt(mean)} />
        <Kpi label="Latest value" value={fmt(latest)} change={latestChange} note="vs previous point" />
        <Kpi label="Peak" value={fmt(peak.value)} note={peak.date} />
        {focus ? (
          <>
            <Kpi label={`${focus.model} MAPE`} value={`${fmt(focus.metrics.MAPE)}%`} accent note={focus.metrics.Remark} />
            <Kpi label={`${focus.model} R²`} value={fmt(focus.metrics.R2)} accent />
            {SCORECARD.map((s) => {
              const v = focus.metrics[s.key] ?? null
              const status = s.status(v)
              return (
                <Kpi key={s.key} label={`${focus.model} ${METRIC_LABELS[s.key]}`} accent
                  value={v === null ? '–' : `${v > 0 && s.key !== 'WMAPE' ? '+' : ''}${fmt(v)}${s.suffix}`}
                  note={status && <span className={`remark ${status.tone}`}>{status.label}</span>} />
              )
            })}
            <Kpi label={`Forecast total (${horizon})`} value={fmt(forecastTotal, 0)} change={forecastChange}
              note={`vs last ${horizon} actual`} accent />
          </>
        ) : (
          <div className="kpi kpi-empty">
            <span className="kpi-label">Model KPIs</span>
            {onOpenForecasting ? (
              <>
                <span className="muted">Run a forecast to see model KPIs.</span>
                <button className="button secondary" onClick={onOpenForecasting}>Go to Model Execution</button>
              </>
            ) : <span className="muted">No forecast was stored for this transaction.</span>}
          </div>
        )}
      </div>

      <InteractiveLineChart
        title={`📊 Data Plot — ${valueColumn}`}
        data={dataRows}
        height={320}
        brush
        lines={[
          { key: 'actual', name: 'Actual', color: 'var(--blue)', width: 2 },
          ...(rolling ? [{ key: 'rolling', name: `${rolling}-point rolling avg`, color: 'var(--orange)', width: 2, dashed: true }] : []),
        ]}
        refLines={showMean ? [{ y: mean, label: `Mean ${fmt(mean, 1)}` }] : []}
      />

      {models.length > 0 ? (
        <>
          <div className="grid-2">
            <InteractiveLineChart
              title="🎯 Fitted vs Actual"
              data={fittedRows}
              height={340}
              lines={[{ key: 'actual', name: 'Actual', color: 'var(--text)', width: 2.5 }, ...modelLines]}
            />
            <InteractiveLineChart
              title="🔮 Forecast"
              data={forecastRows}
              height={340}
              lines={[{ key: 'actual', name: 'Actual', color: 'var(--text)', width: 2.5 },
                ...modelLines.map((l) => ({ ...l, dashed: true }))]}
              area={lastForecastDate ? { x1: lastActualDate, x2: lastForecastDate, label: 'Forecast horizon' } : null}
            />
          </div>

          <div className="card">
            <h3 className="card-title">🏆 Model Comparison — all metrics</h3>
            <p className="muted small">
              Lower is better for MAPE, WMAPE, MAE and RMSE; higher is better for R²; closest to 0 is best for
              Bias and Tracking Signal. ★ marks the best model per metric.
              Bar height is relative to the largest value of each metric; labels show actual values.
              Click a bar to focus that model, or a legend item to hide it.
            </p>
            <div style={{ width: '100%', height: 360 }}>
              <ResponsiveContainer>
                <BarChart data={metricRows} margin={{ top: 22, right: 16, bottom: 4, left: 8 }} barCategoryGap="18%">
                  <CartesianGrid strokeDasharray="4 4" stroke="var(--grid)" vertical={false} />
                  <XAxis dataKey="metric" interval={0} height={40}
                    tick={({ x, y, payload }) => (
                      <text x={x} y={y + 14} textAnchor="middle" fontSize={12} fontWeight={600} fill="var(--text)">
                        {payload.value.split(' ').map((word, k) => <tspan key={k} x={x} dy={k ? 13 : 0}>{word}</tspan>)}
                      </text>
                    )} />
                  <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => `${fmt(v, 0)}%`} domain={[(min) => Math.min(0, min), 100]}
                    label={{ value: '% of metric max', angle: -90, position: 'insideLeft', fontSize: 11, fill: 'var(--text-muted)' }} />
                  <ReferenceLine y={0} stroke="var(--border)" />
                  <Tooltip {...tooltipStyle} cursor={{ fill: 'var(--row-alt)' }}
                    formatter={(v, name, item) => {
                      const i = item.dataKey.slice(1)
                      return [`${fmt(item.payload[`raw${i}`])}${item.payload[`best${i}`] ? ' ★' : ''}`, name]
                    }} />
                  <Legend wrapperStyle={{ fontSize: 12, cursor: 'pointer' }} onClick={(e) => setFocusModel(e.value)} />
                  {models.map((m, i) => (
                    <Bar key={m.model} dataKey={`m${i}`} name={m.model} fill={colors[i]} radius={[4, 4, 0, 0]}
                      fillOpacity={m.model === focusModel ? 1 : 0.5} stroke={m.model === focusModel ? 'var(--text)' : 'none'}
                      cursor="pointer" isAnimationActive={false} onClick={() => setFocusModel(m.model)}
                      label={(p) => {
                        const raw = metricRows[p.index][`raw${i}`]
                        if (raw === null || raw === undefined) return null
                        // Negative bars (R² < 0) get their label below the bar
                        const y = raw < 0 ? Math.max(p.y, p.y + p.height) + 12 : Math.min(p.y, p.y + p.height) - 5
                        return (
                          <text key={p.index} x={p.x + p.width / 2} y={y} textAnchor="middle" fontSize={10} fill="var(--text)">
                            {fmt(raw, Math.abs(raw) < 10 ? 2 : 1)}{metricRows[p.index][`best${i}`] ? ' ★' : ''}
                          </text>
                        )
                      }} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="card scorecard">
            <h3 className="card-title">📋 Demand Planning Scorecard — beyond MAPE</h3>
            <p className="muted small">
              MAPE alone breaks down when demand is zero or low and does not show bias or business impact.
              WMAPE weights errors by volume, Bias shows systematic over/under-forecasting, and the Tracking Signal
              flags bias that builds up over time. Measured on the fitted (in-sample) period. Click a row to focus that model.
            </p>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    {SCORECARD.map((s) => <th key={s.key}>{s.name}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {models.map((m) => (
                    <tr key={m.model} className={`clickable ${m.model === focusModel ? 'focused' : ''}`}
                      onClick={() => setFocusModel(m.model)}>
                      <td><strong>{m.model}</strong></td>
                      {SCORECARD.map((s) => {
                        const v = m.metrics[s.key] ?? null
                        const status = s.status(v)
                        return (
                          <td key={s.key}>
                            <span className="score-value">
                              {v === null ? '–' : `${v > 0 && s.key !== 'WMAPE' ? '+' : ''}${fmt(v)}${s.suffix}`}
                            </span>{' '}
                            {status && <span className={`remark ${status.tone}`}>{status.label}</span>}
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
                <tfoot>
                  <tr>
                    <td className="muted">When to use</td>
                    {SCORECARD.map((s) => <td key={s.key} className="muted">{s.use}</td>)}
                  </tr>
                  <tr>
                    <td className="muted">Threshold</td>
                    {SCORECARD.map((s) => <td key={s.key} className="muted">{s.threshold}</td>)}
                  </tr>
                </tfoot>
              </table>
            </div>
            <p className="formula-note">
              <span>WMAPE = Σ|A − F| ÷ Σ|A| × 100</span>
              <span>Bias % = Σ(F − A) ÷ ΣA × 100 <em>(+ = over-forecast)</em></span>
              <span>TS = RSFE ÷ MAD, RSFE = Σ(A − F), MAD = (1/n)·Σ|A − F| <em>(+ = under-forecast)</em></span>
            </p>
          </div>
        </>
      ) : (
        <div className="alert info">
          {onOpenForecasting ? (
            <>
              🔮 Fitted, forecast and model comparison charts appear here after you run a forecast in the{' '}
              <button className="link-button" onClick={onOpenForecasting}>Model Execution</button> page.
            </>
          ) : '🔮 No forecast was stored for this transaction, so only the data view is available.'}
        </div>
      )}
    </>
  )
}

function Kpi({ label, value, note, change, accent }) {
  return (
    <div className={`kpi ${accent ? 'accent' : ''}`}>
      <span className="kpi-label">{label}</span>
      <span className="kpi-value">{value}</span>
      {(change !== undefined || note) && (
        <span className="kpi-note">
          {change !== undefined && change !== null && (
            <span className={change >= 0 ? 'delta up' : 'delta down'}>{change >= 0 ? '▲' : '▼'} {fmt(Math.abs(change), 1)}%</span>
          )}{' '}
          {note}
        </span>
      )}
    </div>
  )
}

// Line chart whose legend toggles series on and off
function InteractiveLineChart({ title, data, lines, height, brush, refLines = [], area }) {
  const [hidden, setHidden] = useState([])
  const toggle = (key) => setHidden((h) => (h.includes(key) ? h.filter((k) => k !== key) : [...h, key]))

  return (
    <div className="card chart-card">
      <h3 className="card-title">{title}</h3>
      <p className="muted small">Click a legend item to hide or show it{brush ? '; drag the slider below to zoom' : ''}.</p>
      <div style={{ width: '100%', height }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
            <CartesianGrid strokeDasharray="4 4" stroke="var(--grid)" />
            <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={24} />
            <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => fmt(v, 1)} domain={['auto', 'auto']} />
            <Tooltip {...tooltipStyle} formatter={(v) => fmt(v)} />
            <Legend wrapperStyle={{ fontSize: 12, cursor: 'pointer' }} onClick={(e) => toggle(e.dataKey)}
              formatter={(value, entry) => (
                <span style={{ color: hidden.includes(entry.dataKey) ? 'var(--text-muted)' : 'var(--text)',
                  textDecoration: hidden.includes(entry.dataKey) ? 'line-through' : 'none' }}>{value}</span>
              )} />
            {area && (
              <ReferenceArea x1={area.x1} x2={area.x2} fill="var(--gold)" fillOpacity={0.08}
                label={{ value: area.label, position: 'insideTop', fontSize: 11, fill: 'var(--text-muted)' }} />
            )}
            {area && <ReferenceLine x={area.x1} stroke="var(--text-muted)" strokeDasharray="3 3" />}
            {refLines.map((r) => (
              <ReferenceLine key={r.label} y={r.y} stroke="var(--red)" strokeDasharray="5 4"
                label={{ value: r.label, position: 'insideTopRight', fontSize: 11, fill: 'var(--red)' }} />
            ))}
            {lines.map((l) => (
              <Line key={l.key} type="monotone" dataKey={l.key} name={l.name} stroke={l.color}
                strokeWidth={l.width ?? 2} strokeDasharray={l.dashed ? '6 4' : undefined}
                hide={hidden.includes(l.key)} dot={data.length <= 40 ? { r: 2 } : false}
                activeDot={{ r: 4 }} connectNulls={false} isAnimationActive={false} />
            ))}
            {brush && data.length > 6 && (
              <Brush key={data.length} dataKey="date" height={24} stroke="var(--primary)" fill="var(--surface)"
                travellerWidth={8} tickFormatter={() => ''} />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
