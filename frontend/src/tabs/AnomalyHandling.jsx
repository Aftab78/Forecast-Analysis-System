import { fmt, TimeLineChart } from '../components/charts.jsx'

export default function AnomalyHandling({ result, strategy, onStrategyChange, valueColumn, disabled }) {
  if (!result) return <div className="alert info">📂 Please upload data in the 'Upload Data' tab.</div>

  const data = result.series.map((p) => ({
    date: p.date, value: p.value, upper: result.upperBound, lower: result.lowerBound,
  }))

  return (
    <>
      <div className="controls">
        {result.hasOutliers ? (
          <>
            <label className="field">
              <span className="field-label">Select Outlier Handling Strategy</span>
              <select value={strategy} disabled={disabled} onChange={(e) => onStrategyChange(e.target.value)}>
                {result.strategies.map((s) => <option key={s}>{s}</option>)}
              </select>
            </label>
            <div className="alert warn inline">🚨 Detected {result.outlierCount} outlier(s) outside the IQR bounds.</div>
          </>
        ) : (
          <div className="alert success inline">✔️ No outliers detected.</div>
        )}
        <span className="pill">Lower bound: {fmt(result.lowerBound)}</span>
        <span className="pill">Upper bound: {fmt(result.upperBound)}</span>
      </div>

      <TimeLineChart data={data} yLabel={valueColumn} height={380}
        lines={[
          { key: 'value', name: 'Data', color: 'var(--blue)' },
          { key: 'upper', name: 'Upper Bound', color: 'var(--red)', dashed: true },
          { key: 'lower', name: 'Lower Bound', color: 'var(--orange)', dashed: true },
        ]} />
    </>
  )
}
