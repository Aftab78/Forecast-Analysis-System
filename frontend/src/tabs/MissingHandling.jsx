import { TimeLineChart } from '../components/charts.jsx'

const METHODS = ['Mean', 'Median', 'Mode', 'Forward Fill', 'Backward Fill', 'Linear Interpolation',
  'K-Nearest', 'Best Fill', 'Drop Rows']

export default function MissingHandling({ result, method, onMethodChange, valueColumn, disabled }) {
  if (!result) return <div className="alert info">📂 Please upload data in the 'Upload Data' tab.</div>

  const original = result.original.map((p) => ({ date: p.date, value: p.value }))
  const handled = result.handled.map((p) => ({ date: p.date, value: p.value }))

  return (
    <>
      <div className="controls">
        <label className="field">
          <span className="field-label">Select Imputation Method</span>
          <select value={method} disabled={disabled || !result.hasMissing} onChange={(e) => onMethodChange(e.target.value)}>
            {(result.methods ?? METHODS).map((m) => <option key={m}>{m}</option>)}
          </select>
        </label>
        {!result.hasMissing && <div className="alert success inline">✔️ No missing values detected.</div>}
      </div>

      {result.hasMissing ? (
        <div className="grid-2">
          <TimeLineChart title="Original Data" data={original} yLabel={valueColumn}
            lines={[{ key: 'value', name: 'Original Data', color: 'var(--blue)' }]} />
          <TimeLineChart title="Missing handled data" data={handled} yLabel={valueColumn}
            lines={[{ key: 'value', name: 'Filled Data', color: 'var(--green)' }]} />
        </div>
      ) : (
        <TimeLineChart title="Original Data" data={original} yLabel={valueColumn} height={300}
          lines={[{ key: 'value', name: 'Original Data', color: 'var(--blue)' }]} />
      )}
    </>
  )
}
