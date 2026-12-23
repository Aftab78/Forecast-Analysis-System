import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts'
import { fmt, TimeLineChart } from '../components/charts.jsx'
import Icon from '../components/Icon.jsx'
import { Card, Empty, FormRow, Kpi, Status } from '../components/ui.jsx'

const STRATEGY_EFFECT = { 'IQR Outliers': 'removed', 'Cap Outliers': 'capped', 'Do Nothing': 'kept' }

export default function DataCleaning({
  dataResult, missingResult, anomalyResult, missingMethod, anomalyStrategy,
  onMissingMethod, onAnomalyStrategy, valueColumn, busy, onNext, onBack,
}) {
  if (!dataResult || !missingResult || !anomalyResult) {
    return (
      <Empty icon="ingest" action={<button className="button primary" onClick={onBack}>Go to Data Ingestion</button>}>
        {busy ? 'Cleaning data…' : 'Upload data on the Data Ingestion page to start cleaning.'}
      </Empty>
    )
  }

  const total = missingResult.original.length
  const imputed = missingResult.original.filter((p) => p.value === null).length
  const anomalous = anomalyResult.outlierCount
  const clean = Math.max(0, total - imputed - anomalous)
  const pct = (n) => (total ? (n / total) * 100 : 0)

  const health = [
    { name: 'Clean', value: clean, color: 'var(--brand)' },
    { name: 'Imputed', value: imputed, color: 'var(--brand-soft)' },
    { name: 'Anomalous', value: anomalous, color: 'var(--red)' },
  ]

  const log = [
    { op: 'Series selection', setting: `${dataResult.columns.length} columns`, done: true,
      records: `${dataResult.rows.length} rows` },
    { op: 'Fill missing values', setting: missingResult.hasMissing ? missingMethod : '—',
      done: missingResult.hasMissing, skipped: !missingResult.hasMissing,
      records: missingResult.hasMissing ? `${imputed} imputed` : 'No gaps' },
    { op: 'Handle outliers (IQR)', setting: anomalyResult.hasOutliers ? anomalyStrategy : '—',
      done: anomalyResult.hasOutliers, skipped: !anomalyResult.hasOutliers,
      records: anomalyResult.hasOutliers ? `${anomalous} ${STRATEGY_EFFECT[anomalyStrategy] ?? 'handled'}` : 'No outliers' },
  ]

  const original = missingResult.original.map((p) => ({ date: p.date, value: p.value }))
  const handled = missingResult.handled.map((p) => ({ date: p.date, value: p.value }))
  const bounded = anomalyResult.series.map((p) => ({
    date: p.date, value: p.value, upper: anomalyResult.upperBound, lower: anomalyResult.lowerBound,
  }))

  return (
    <>
      <div className="kpi-row">
        <Kpi label="Total Records" value={fmt(dataResult.rows.length, 0)} note={`${total} time points`} />
        <Kpi label="Identified Anomalies" value={`${fmt(pct(anomalous), 1)}%`} note={`${anomalous} outside IQR bounds`} />
        <Kpi label="Missing Value Gaps" value={`${fmt(pct(imputed), 1)}%`} note={`${imputed} missing ${valueColumn ?? 'values'}`} />
        <Kpi label="Data Consistency Score" value={`${fmt(pct(clean), 1)}%`} note="Points neither missing nor anomalous" />
      </div>

      <div className="grid-2">
        <Card title="Cleaning Operations" icon="broom">
          <div className="form-rows">
            <FormRow label="Fill Missing Values">
              <select value={missingMethod} disabled={busy || !missingResult.hasMissing}
                onChange={(e) => onMissingMethod(e.target.value)}>
                {missingResult.methods.map((m) => <option key={m}>{m}</option>)}
              </select>
            </FormRow>
            <FormRow label="Handle Outliers">
              <select value={anomalyStrategy} disabled={busy || !anomalyResult.hasOutliers}
                onChange={(e) => onAnomalyStrategy(e.target.value)}>
                {anomalyResult.strategies.map((s) => <option key={s}>{s}</option>)}
              </select>
            </FormRow>
            <FormRow label="IQR Bounds">
              <span className="bounds">{fmt(anomalyResult.lowerBound)} – {fmt(anomalyResult.upperBound)}</span>
            </FormRow>
          </div>
          {!missingResult.hasMissing && <p className="hint"><Icon name="check" size={16} /> No missing values detected.</p>}
          {!anomalyResult.hasOutliers && <p className="hint"><Icon name="check" size={16} /> No outliers detected.</p>}
        </Card>

        <Card title="Data Health" icon="shield">
          <div className="health">
            <div className="health-chart">
              <ResponsiveContainer>
                <PieChart>
                  <Pie data={health} dataKey="value" nameKey="name" innerRadius="62%" outerRadius="95%"
                    startAngle={90} endAngle={-270} stroke="var(--surface)" strokeWidth={2} isAnimationActive={false}>
                    {health.map((h) => <Cell key={h.name} fill={h.color} />)}
                  </Pie>
                  <Tooltip formatter={(v, n) => [`${v} (${fmt(pct(v), 1)}%)`, n]} />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <ul className="legend-list">
              {health.map((h) => (
                <li key={h.name}><span className="dot" style={{ background: h.color }} />{h.name}: {fmt(pct(h.value), 1)}%</li>
              ))}
            </ul>
          </div>
        </Card>
      </div>

      <Card title="Cleaning Log" icon="filter" className="log-card">
        <div className="log-body">
          <div className="table-wrap">
            <table className="data-table compact">
              <thead><tr><th>Operation</th><th>Setting</th><th>Status</th><th>Records</th></tr></thead>
              <tbody>
                {log.map((l) => (
                  <tr key={l.op}>
                    <td>{l.op}</td>
                    <td>{l.setting}</td>
                    <td>
                      {busy ? <Status tone="info">Running</Status>
                        : l.skipped ? <Status tone="neutral">Not needed</Status>
                          : <Status tone="good">Completed</Status>}
                    </td>
                    <td className="num">{l.records}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <button className="button primary lg" disabled={busy} onClick={onNext}>
            Continue to Feature Engineering <Icon name="arrowRight" size={18} />
          </button>
        </div>
      </Card>

      {missingResult.hasMissing ? (
        <div className="grid-2">
          <TimeLineChart title="Original Data" data={original} yLabel={valueColumn}
            lines={[{ key: 'value', name: 'Original Data', color: 'var(--brand)' }]} />
          <TimeLineChart title="Missing Values Filled" data={handled} yLabel={valueColumn}
            lines={[{ key: 'value', name: 'Filled Data', color: 'var(--green)' }]} />
        </div>
      ) : null}
      <TimeLineChart title="Outlier Detection (IQR bounds)" data={bounded} yLabel={valueColumn} height={340}
        lines={[
          { key: 'value', name: 'Data', color: 'var(--brand)' },
          { key: 'upper', name: 'Upper Bound', color: 'var(--red)', dashed: true },
          { key: 'lower', name: 'Lower Bound', color: 'var(--orange)', dashed: true },
        ]} />
    </>
  )
}
