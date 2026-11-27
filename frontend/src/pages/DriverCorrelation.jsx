import { useEffect, useMemo, useState } from 'react'
import {
  Bar, CartesianGrid, ComposedChart, Legend, Line, ReferenceArea, ReferenceLine, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api } from '../api.js'
import { ChartCard, fmt } from '../components/charts.jsx'
import { Card, ErrorBox, Loading, Status } from '../components/ui.jsx'

const STRENGTH_TONE = { Strong: 'good', Moderate: 'info', Weak: 'warn', Negligible: 'neutral' }

// Correlation between the demand series and every driver / feature column of the selected series.
export default function DriverCorrelation({ sessionId, version, selectedFeatures, timeFreq }) {
  const [state, setState] = useState({ version: 0, data: null, error: null })
  const [focus, setFocus] = useState(null)

  useEffect(() => {
    if (!sessionId || !version || state.version === version) return
    let cancelled = false
    setState((s) => ({ ...s, data: null, error: null }))
    api.correlation(sessionId)
      .then((data) => { if (!cancelled) setState({ version, data, error: null }) })
      .catch((e) => { if (!cancelled) setState({ version, data: null, error: e.message }) })
    return () => { cancelled = true }
  }, [sessionId, version, state.version])

  const result = state.version === version ? state.data : null
  const drivers = result?.drivers ?? []
  const current = drivers.find((d) => d.feature === focus) ?? drivers[0]
  const unit = timeFreq === 'MS' ? 'month' : timeFreq === 'D' ? 'day' : 'period'

  if (!version) return null
  return (
    <>
      <h3 className="section-title">Demand Drivers — Correlation with {result?.target ?? 'demand'}</h3>
      {state.error && <ErrorBox>{state.error}</ErrorBox>}
      {!result && !state.error && <Card><Loading>Measuring driver correlation…</Loading></Card>}
      {result && !drivers.length && (
        <Card>
          <p className="muted">
            {result.skipped.length
              ? `The feature columns (${result.skipped.join(', ')}) are not numeric, so correlation cannot be measured.`
              : 'This dataset has no driver / feature columns. Add columns after the demand column (e.g. price, promotion, temperature) to see how they relate to demand.'}
          </p>
        </Card>
      )}
      {result && drivers.length > 0 && (
        <>
          <Card title="Driver Ranking">
            <p className="muted small corr-intro">
              Ranked by strength of the relationship with {result.target} over {result.observations} periods.
              Correlation runs from −1 (moves opposite) to +1 (moves together). <em>Change corr.</em> compares
              period-to-period changes, which filters out a shared trend; <em>Lead</em> is how many {unit}s
              earlier the driver relates most strongly to demand.
            </p>
            <div className="table-wrap">
              <table className="data-table compact corr-table">
                <thead>
                  <tr>
                    <th>Driver</th><th>Correlation (Pearson)</th><th>Strength</th><th>Rank corr.</th>
                    <th>Change corr.</th><th>Lead</th><th>Significance</th><th>In model</th>
                  </tr>
                </thead>
                <tbody>
                  {drivers.map((d) => (
                    <tr key={d.feature} className={current?.feature === d.feature ? 'selected' : ''}
                      onClick={() => setFocus(d.feature)} style={{ cursor: 'pointer' }}>
                      <td><strong>{d.feature}</strong>{d.missing > 0 && <span className="muted"> ({d.missing} missing)</span>}</td>
                      <td><CorrBar value={d.pearson} /></td>
                      <td><Status tone={STRENGTH_TONE[d.strength]}>{d.strength}{d.pearson !== null && d.strength !== 'Negligible' ? ` ${d.direction.toLowerCase()}` : ''}</Status></td>
                      <td className="num">{fmt(d.spearman, 2)}</td>
                      <td className="num">{fmt(d.changeCorr, 2)}</td>
                      <td className="num">{d.bestLag ? `${d.bestLag} ${unit}${d.bestLag > 1 ? 's' : ''} (${fmt(d.bestLagCorr, 2)})` : d.bestLag === 0 ? 'Same period' : '–'}</td>
                      <td>{d.pValue === null ? '–' : d.significant
                        ? <Status tone="good">p = {fmt(d.pValue, 3)}</Status>
                        : <Status tone="neutral">p = {fmt(d.pValue, 2)}</Status>}</td>
                      <td>{selectedFeatures.includes(d.feature) ? <Status tone="info">Selected</Status> : <span className="muted">–</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Insights drivers={drivers} target={result.target} unit={unit} selected={selectedFeatures} />
          </Card>

          {current && (
            <div className="grid-2">
              <DriverScatter driver={current} target={result.target} drivers={drivers} onFocus={setFocus} />
              <LagProfile driver={current} unit={unit} />
            </div>
          )}

          <CorrelationMatrix matrix={result.matrix} />
        </>
      )}
    </>
  )
}

// Diverging bar centred on zero
function CorrBar({ value }) {
  if (value === null || value === undefined) return <span className="muted">undefined</span>
  const width = Math.min(Math.abs(value), 1) * 50
  return (
    <span className="bar-cell">
      <span className="corr-track">
        <span className={`corr-fill ${value < 0 ? 'neg' : 'pos'}`}
          style={value < 0 ? { right: '50%', width: `${width}%` } : { left: '50%', width: `${width}%` }} />
      </span>
      <span className="num corr-num">{value > 0 ? '+' : ''}{fmt(value, 2)}</span>
    </span>
  )
}

function Insights({ drivers, target, unit, selected }) {
  const lines = []
  for (const d of drivers) {
    if (d.pearson === null) {
      lines.push(<><strong>{d.feature}</strong> is constant over this series, so it cannot explain changes in {target}.</>)
      continue
    }
    const dir = d.pearson >= 0 ? `rises with ${d.feature}` : `falls as ${d.feature} rises`
    const trendOnly = Math.abs(d.pearson) >= 0.4 && (d.changeCorr === null || Math.abs(d.changeCorr) < 0.2)
    const leads = d.bestLag > 0 && Math.abs(d.bestLagCorr) >= Math.abs(d.pearson) + 0.1
    if (leads) {
      lines.push(<><strong>{d.feature}</strong> leads demand by {d.bestLag} {unit}{d.bestLag > 1 ? 's' : ''} (r = {fmt(d.bestLagCorr, 2)} vs {fmt(d.pearson, 2)} in the same period). A lagged version of this column is likely a better predictor.</>)
    } else if (trendOnly) {
      lines.push(<><strong>{d.feature}</strong> looks related (r = {fmt(d.pearson, 2)}), but their period-to-period changes are not — mostly a shared trend, so treat it with caution.</>)
    } else if (d.significant && Math.abs(d.pearson) >= 0.4) {
      lines.push(<><strong>{d.feature}</strong>: {d.strength.toLowerCase()} relationship — {target} {dir} (r = {fmt(d.pearson, 2)}).{!selected.includes(d.feature) ? ' Worth selecting for multivariate models.' : ''}</>)
    } else if (!d.significant && Math.abs(d.pearson) < 0.2 && !(d.bestLag > 0)) {
      lines.push(<><strong>{d.feature}</strong> shows no meaningful link to {target}{selected.includes(d.feature) ? ' — consider dropping it from the model.' : '.'}</>)
    }
  }
  if (!lines.length) return null
  return (
    <div className="corr-insights">
      <h4>What this means</h4>
      <ul>{lines.map((l, i) => <li key={i}>{l}</li>)}</ul>
      <p className="muted small">Correlation measures association, not cause, and only captures straight-line (Pearson) or ranked (Spearman) relationships.</p>
    </div>
  )
}

function DriverScatter({ driver, target, drivers, onFocus }) {
  const points = driver.scatter
  const fit = useMemo(() => {
    const n = points.length
    if (n < 2) return []
    const mx = points.reduce((s, p) => s + p.x, 0) / n
    const my = points.reduce((s, p) => s + p.y, 0) / n
    const sxx = points.reduce((s, p) => s + (p.x - mx) ** 2, 0)
    if (!sxx) return []
    const slope = points.reduce((s, p) => s + (p.x - mx) * (p.y - my), 0) / sxx
    const xs = points.map((p) => p.x)
    const [lo, hi] = [Math.min(...xs), Math.max(...xs)]
    return [{ x: lo, fit: my + slope * (lo - mx) }, { x: hi, fit: my + slope * (hi - mx) }]
  }, [points])

  return (
    <div className="card">
      <header className="card-head">
        <h3 className="card-title">{target} vs {driver.feature}</h3>
        <div className="card-head-end">
          <select value={driver.feature} onChange={(e) => onFocus(e.target.value)} aria-label="Driver">
            {drivers.map((d) => <option key={d.feature} value={d.feature}>{d.feature}</option>)}
          </select>
        </div>
      </header>
      <div style={{ width: '100%', height: 280 }}>
        <ResponsiveContainer>
          <ComposedChart margin={{ top: 8, right: 16, bottom: 18, left: 8 }}>
            <CartesianGrid strokeDasharray="4 4" stroke="var(--grid)" />
            <XAxis type="number" dataKey="x" domain={['auto', 'auto']} tick={{ fontSize: 11 }} tickFormatter={(v) => fmt(v, 1)}
              label={{ value: driver.feature, position: 'insideBottom', offset: -10, fontSize: 12 }} />
            <YAxis type="number" dataKey="y" domain={['auto', 'auto']} tick={{ fontSize: 11 }} tickFormatter={(v) => fmt(v, 0)} />
            <Tooltip cursor={{ strokeDasharray: '3 3' }}
              content={({ payload }) => {
                const p = payload?.[0]?.payload
                if (!p || p.fit !== undefined) return null
                return (
                  <div className="chart-tip">
                    <div>{p.date}</div>
                    <div>{driver.feature}: {fmt(p.x)}</div>
                    <div>{target}: {fmt(p.y)}</div>
                  </div>
                )
              }} />
            <Scatter data={points} name="Periods" fill="var(--brand)" fillOpacity={0.75} isAnimationActive={false} />
            <Line data={fit} dataKey="fit" name="Linear fit" stroke="var(--orange)" strokeWidth={2} dot={false}
              isAnimationActive={false} legendType="line" />
            <Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

function LagProfile({ driver, unit }) {
  // Bars outside ±1.96/√n are significant at 5%
  const n = driver.observations
  const band = n > 3 ? 1.96 / Math.sqrt(n) : null
  const rows = driver.lags.map((l) => ({ ...l, label: l.lag === 0 ? '0' : `${l.lag}` }))
  return (
    <ChartCard title={`Lead / lag profile — ${driver.feature} ${unit}s earlier`} height={280}>
      <ComposedChart data={rows} margin={{ top: 8, right: 16, bottom: 18, left: 8 }}>
        <CartesianGrid strokeDasharray="4 4" stroke="var(--grid)" />
        <XAxis dataKey="label" tick={{ fontSize: 11 }}
          label={{ value: `Lag (${unit}s the driver leads demand)`, position: 'insideBottom', offset: -10, fontSize: 12 }} />
        <YAxis domain={[-1, 1]} tick={{ fontSize: 11 }} />
        <Tooltip formatter={(v) => fmt(v, 3)} labelFormatter={(l) => `Lag ${l}`} />
        {band && <ReferenceArea y1={-band} y2={band} fill="var(--brand-soft)" fillOpacity={0.6} stroke="none" />}
        <ReferenceLine y={0} stroke="var(--text-muted)" />
        <Bar dataKey="value" name="Correlation" fill="var(--brand)" barSize={10} isAnimationActive={false} />
      </ComposedChart>
    </ChartCard>
  )
}

function CorrelationMatrix({ matrix }) {
  const { columns, values } = matrix
  if (!columns || columns.length < 2) return null
  const cellStyle = (v) => {
    if (v === null || v === undefined) return {}
    const pct = Math.round(Math.min(Math.abs(v), 1) * 85)
    const color = v >= 0 ? 'var(--brand)' : 'var(--red)'
    return {
      background: `color-mix(in srgb, ${color} ${pct}%, var(--surface))`,
      color: Math.abs(v) > 0.55 ? '#fff' : 'var(--text)',
    }
  }
  return (
    <Card title="Correlation Matrix">
      <p className="muted small corr-intro">
        How drivers relate to demand and to each other. Two drivers that are strongly correlated with each
        other (|r| ≥ 0.8) carry overlapping information; using both can make multivariate models unstable.
      </p>
      <div className="table-wrap">
        <table className="corr-matrix">
          <thead>
            <tr><th /> {columns.map((c) => <th key={c} scope="col">{c}</th>)}</tr>
          </thead>
          <tbody>
            {columns.map((row, i) => (
              <tr key={row}>
                <th scope="row">{row}</th>
                {values[i].map((v, j) => (
                  <td key={columns[j]} style={cellStyle(v)} title={`${row} × ${columns[j]}: ${fmt(v, 3)}`}>{fmt(v, 2)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}
