import { useEffect, useState } from 'react'
import {
  Area, Bar, CartesianGrid, ComposedChart, Legend, Line, ReferenceLine, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api } from '../api.js'
import { ChartCard, fmt, TimeLineChart } from '../components/charts.jsx'

export default function StatisticalAnalysis({ sessionId, version, active, valueColumn }) {
  const [result, setResult] = useState(null)
  const [loadedVersion, setLoadedVersion] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  // Fetch lazily: only when the tab is visible and the cleaned data has changed
  useEffect(() => {
    if (!active || !sessionId || !version || version === loadedVersion) return
    let cancelled = false
    setLoading(true)
    setError(null)
    api.analysis(sessionId)
      .then((res) => { if (!cancelled) { setResult(res); setLoadedVersion(version) } })
      .catch((e) => { if (!cancelled) setError(e.message) })
      .finally(() => { if (!cancelled) setLoading(false) })
    return () => { cancelled = true }
  }, [active, sessionId, version, loadedVersion])

  if (!version) return <div className="alert info">📂 Please clean data in the 'Anomaly Handling' tab.</div>
  if (error) return <div className="alert error">⚠️ {error}</div>
  if (loading || !result) return <div className="loading"><span className="spinner" /> Running statistical analysis…</div>

  const { params, bifurcation } = result

  return (
    <>
      <h3 className="section-title">
        📊 α, β, and γ Parameters &amp; Forecast Value Bifurcation 🔀 based on Holt-Winters Model Forecast
      </h3>
      <div className="metrics">
        <Metric label="α parameter for Level" value={params.alpha} />
        <Metric label="β parameter for Trend" value={params.beta} />
        <Metric label="γ parameter for Season" value={params.gamma} />
        <Metric label="Forecasted Qty (FC)" value={bifurcation.forecast} accent />
        <Metric label="Level fraction of FC" value={bifurcation.level} />
        <Metric label="Trend fraction of FC" value={bifurcation.trend} />
        <Metric label="Season fraction of FC" value={bifurcation.season} />
      </div>

      <h3 className="section-title">Seasonal Decomposition</h3>
      <div className="grid-3">
        <TimeLineChart title="Trend" data={result.decomposition} height={200}
          lines={[{ key: 'trend', name: 'Trend', color: 'var(--green)' }]} />
        <TimeLineChart title="Seasonality" data={result.decomposition} height={200}
          lines={[{ key: 'seasonal', name: 'Seasonality', color: 'var(--orange)' }]} />
        <TimeLineChart title="Residuals" data={result.decomposition} height={200}
          lines={[{ key: 'resid', name: 'Residuals', color: 'var(--red)' }]} />
      </div>

      <div className="grid-2">
        <Correlogram title="Autocorrelation Function (ACF)" data={result.acf} />
        <Correlogram title="Partial Autocorrelation Function (PACF)" data={result.pacf} />
      </div>

      <div className="grid-2">
        <TimeLineChart title="Moving Average of Sales Quantity" data={result.movingAverage} yLabel={valueColumn}
          lines={[
            { key: 'value', name: valueColumn, color: 'var(--blue)' },
            { key: 'ma3', name: 'MA_3', color: 'var(--red)' },
          ]} />
        <ChartCard title="Distribution of Sales Quantity">
          <ComposedChart data={result.histogram} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
            <CartesianGrid strokeDasharray="4 4" stroke="var(--grid)" />
            <XAxis dataKey="center" tickFormatter={(v) => fmt(v, 0)} tick={{ fontSize: 11 }}
              label={{ value: 'Quantity Sold', position: 'insideBottom', offset: -4, fontSize: 12 }} />
            <YAxis tick={{ fontSize: 11 }} allowDecimals={false} />
            <Tooltip labelFormatter={(_, p) => p?.[0]?.payload.bin} formatter={(v) => fmt(v)} />
            <Bar dataKey="count" name="Count" fill="var(--blue-soft)" isAnimationActive={false} />
            <Line type="monotone" dataKey="kde" name="KDE" stroke="var(--blue)" strokeWidth={2} dot={false} isAnimationActive={false} />
          </ComposedChart>
        </ChartCard>
      </div>
    </>
  )
}

function Metric({ label, value, accent }) {
  return (
    <div className={`metric ${accent ? 'accent' : ''}`}>
      <span className="metric-label">{label}</span>
      <span className="metric-value">{fmt(value, 4)}</span>
    </div>
  )
}

function Correlogram({ title, data }) {
  // Confidence band as a stacked area from `lower` to `upper`, like statsmodels' shaded region
  const rows = data.map((d) => ({ ...d, band: [d.lower, d.upper] }))
  return (
    <ChartCard title={title} height={280}>
      <ComposedChart data={rows} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
        <CartesianGrid strokeDasharray="4 4" stroke="var(--grid)" />
        <XAxis dataKey="lag" tick={{ fontSize: 11 }} />
        <YAxis domain={[-1, 1]} tick={{ fontSize: 11 }} />
        <Tooltip formatter={(v) => (Array.isArray(v) ? v.map((x) => fmt(x, 3)).join(' to ') : fmt(v, 3))} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <ReferenceLine y={0} stroke="var(--text-muted)" />
        <Area dataKey="band" name="95% confidence" fill="var(--blue-soft)" stroke="none" isAnimationActive={false} />
        <Bar dataKey="value" name="Correlation" fill="var(--blue)" barSize={6} isAnimationActive={false} />
      </ComposedChart>
    </ChartCard>
  )
}
