import {
  Area, Bar, CartesianGrid, ComposedChart, Legend, Line, ReferenceLine, Tooltip, XAxis, YAxis,
} from 'recharts'
import { ChartCard, fmt, TimeLineChart } from '../components/charts.jsx'
import Icon from '../components/Icon.jsx'
import DriverCorrelation from './DriverCorrelation.jsx'
import { Card, CheckList, Empty, ErrorBox, Loading, Status } from '../components/ui.jsx'

export default function FeatureEngineering({
  upload, selection, dataResult, onSelectionChange, analysis, ready, valueColumn, busy, onNext, onBack,
  sessionId, version,
}) {
  if (!upload || !selection) {
    return (
      <Empty icon="ingest" action={<button className="button primary" onClick={onBack}>Go to Data Cleaning</button>}>
        Upload and clean data before engineering features.
      </Empty>
    )
  }

  const result = analysis.data
  const lags = result
    ? result.acf.filter((d) => d.lag > 0)
      .map((d) => ({ ...d, strength: Math.abs(d.value), significant: Math.abs(d.value) > Math.abs(d.upper) }))
      .sort((a, b) => b.strength - a.strength).slice(0, 6)
    : []

  return (
    <>
      <div className="grid-feature">
        <div className="stack">
          <Card title="Exogenous Features" icon="gear">
            {upload.featureOptions.length ? (
              <>
                <p className="muted small">Extra columns used as regressors by multivariate models.</p>
                <CheckList options={upload.featureOptions} value={selection.features} disabled={busy} columns={2}
                  onChange={(features) => onSelectionChange({ ...selection, features })} />
              </>
            ) : (
              <p className="muted">This dataset has no extra feature columns, so models run univariate on {valueColumn}.</p>
            )}
          </Card>

          <Card title="Holt-Winters Components" icon="bulb">
            {result ? (
              <div className="param-grid">
                <Param label="α — Level smoothing" value={result.params.alpha} />
                <Param label="β — Trend smoothing" value={result.params.beta} />
                <Param label="γ — Season smoothing" value={result.params.gamma} />
                <Param label="Next-period forecast" value={result.bifurcation.forecast} accent />
              </div>
            ) : <AnalysisStatus analysis={analysis} ready={ready} />}
          </Card>
        </div>

        <div className="stack">
          <Card title="Feature Summary">
            <table className="kv-table">
              <tbody>
                <tr><td>Total columns</td><td>{upload.columns.length}</td></tr>
                <tr><td>Target column</td><td>{valueColumn}</td></tr>
                <tr><td>Available features</td><td>{upload.featureOptions.length}</td></tr>
                <tr><td>Selected features</td><td>{selection.features.length}</td></tr>
                <tr><td>Time frequency</td><td>{dataResult?.timeFreq ?? 'not detected'}</td></tr>
              </tbody>
            </table>
          </Card>

          <Card title="Lag Importance (ACF)">
            {result ? (
              <div className="table-wrap">
                <table className="data-table compact">
                  <thead><tr><th>Feature</th><th>Type</th><th>|Autocorrelation|</th></tr></thead>
                  <tbody>
                    {lags.map((l) => (
                      <tr key={l.lag}>
                        <td>Lag_{l.lag}</td>
                        <td>{l.significant ? <Status tone="good">Significant</Status> : <Status tone="neutral">Weak</Status>}</td>
                        <td>
                          <span className="bar-cell">
                            <span className="bar-track"><span className="bar-fill" style={{ width: `${l.strength * 100}%` }} /></span>
                            <span className="num">{fmt(l.strength, 2)}</span>
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : <AnalysisStatus analysis={analysis} ready={ready} />}
          </Card>
        </div>
      </div>

      <DriverCorrelation sessionId={sessionId} version={version} selectedFeatures={selection.features}
        timeFreq={dataResult?.timeFreq} />

      {result && (
        <>
          <h3 className="section-title">Temporal Features — Seasonal Decomposition</h3>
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
            <TimeLineChart title="Moving Average" data={result.movingAverage} yLabel={valueColumn}
              lines={[
                { key: 'value', name: valueColumn, color: 'var(--brand)' },
                { key: 'ma3', name: 'MA_3', color: 'var(--red)' },
              ]} />
            <ChartCard title="Distribution">
              <ComposedChart data={result.histogram} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
                <CartesianGrid strokeDasharray="4 4" stroke="var(--grid)" />
                <XAxis dataKey="center" tickFormatter={(v) => fmt(v, 0)} tick={{ fontSize: 11 }}
                  label={{ value: 'Quantity Sold', position: 'insideBottom', offset: -4, fontSize: 12 }} />
                <YAxis tick={{ fontSize: 11 }} allowDecimals={false} />
                <Tooltip labelFormatter={(_, p) => p?.[0]?.payload.bin} formatter={(v) => fmt(v)} />
                <Bar dataKey="count" name="Count" fill="var(--brand-soft)" isAnimationActive={false} />
                <Line type="monotone" dataKey="kde" name="KDE" stroke="var(--brand)" strokeWidth={2} dot={false} isAnimationActive={false} />
              </ComposedChart>
            </ChartCard>
          </div>
        </>
      )}

      <div className="actions-end">
        <button className="button primary lg" disabled={busy || !ready} onClick={onNext}>
          Continue to Model Execution <Icon name="arrowRight" size={18} />
        </button>
      </div>
    </>
  )
}

function AnalysisStatus({ analysis, ready }) {
  if (!ready) return <p className="muted">Waiting for cleaned data…</p>
  if (analysis.error) return <ErrorBox>{analysis.error}</ErrorBox>
  return <Loading>Running statistical analysis…</Loading>
}

function Param({ label, value, accent }) {
  return (
    <div className={`param ${accent ? 'accent' : ''}`}>
      <span className="param-label">{label}</span>
      <span className="param-value">{fmt(value, 4)}</span>
    </div>
  )
}

function Correlogram({ title, data }) {
  // Confidence band as a range area from `lower` to `upper`, like statsmodels' shaded region
  const rows = data.map((d) => ({ ...d, band: [d.lower, d.upper] }))
  return (
    <ChartCard title={title} height={260}>
      <ComposedChart data={rows} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
        <CartesianGrid strokeDasharray="4 4" stroke="var(--grid)" />
        <XAxis dataKey="lag" tick={{ fontSize: 11 }} />
        <YAxis domain={[-1, 1]} tick={{ fontSize: 11 }} />
        <Tooltip formatter={(v) => (Array.isArray(v) ? v.map((x) => fmt(x, 3)).join(' to ') : fmt(v, 3))} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <ReferenceLine y={0} stroke="var(--text-muted)" />
        <Area dataKey="band" name="95% confidence" fill="var(--brand-soft)" stroke="none" isAnimationActive={false} />
        <Bar dataKey="value" name="Correlation" fill="var(--brand)" barSize={6} isAnimationActive={false} />
      </ComposedChart>
    </ChartCard>
  )
}
