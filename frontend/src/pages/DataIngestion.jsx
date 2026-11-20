import { useEffect, useState } from 'react'
import { api } from '../api.js'
import { fmt } from '../components/charts.jsx'
import Icon from '../components/Icon.jsx'
import { Card, FormRow, Ring } from '../components/ui.jsx'

const PAGE_SIZES = [5, 10, 25]

// Only CSV upload is wired to the backend today; the other sources from the design are shown as upcoming.
const SOURCES = [
  { id: 'csv', label: 'Custom File Upload (CSV)', available: true },
  { id: 'erp', label: 'ERP Connectors (SAP, Oracle)' },
  { id: 'pos', label: 'POS Systems' },
  { id: 'api', label: 'External APIs (Weather, Holidays)' },
]

export default function DataIngestion({ upload, fileName, selection, dataResult, onUpload, onSelectionChange, busy, onNext }) {
  const update = (patch) => onSelectionChange({ ...selection, ...patch })
  // Selects post string values; map them back to the original (possibly numeric) option
  const pick = (options, value) => options.find((o) => String(o) === value)
  const onRegionChange = (region) => {
    const skus = upload.skusByRegion[String(region)] ?? []
    update({ region, sku: skus.includes(selection.sku) ? selection.sku : skus[0] })
  }

  const rows = dataResult?.rows ?? []
  const cells = rows.length * (dataResult?.columns.length ?? 0)
  const completeness = cells ? ((cells - dataResult.missingCount) / cells) * 100 : 0

  return (
    <>
      <div className="grid-2">
        <Card title="Data Sources" icon="cloud">
          <div className="check-list">
            {SOURCES.map((s) => (
              <label key={s.id} className={`check-item ${s.available ? '' : 'disabled'}`}>
                <input type="checkbox" checked={Boolean(s.available)} disabled readOnly />
                <span>{s.label}</span>
                {!s.available && <span className="tag">Coming soon</span>}
              </label>
            ))}
          </div>
          <label className={`file-drop ${busy ? 'disabled' : ''}`}>
            <input type="file" accept=".csv" disabled={busy}
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) onUpload(file)
                e.target.value = ''
              }} />
            <Icon name="upload" size={22} />
            <span>{fileName ? <>Replace <strong>{fileName}</strong></> : 'Upload a CSV file containing time series data'}</span>
            <small>Click to browse (.csv)</small>
          </label>
          <a className="link-inline" href={api.templateUrl} download="data_template.csv">
            <Icon name="download" size={16} /> Download sample data template
          </a>
        </Card>

        <Card title="Configuration" icon="gear">
          {!upload ? (
            <p className="muted">Upload a file to configure the date column, forecast hierarchy and sales column.</p>
          ) : (
            <div className="form-rows">
              <FormRow label="Date Column">
                <select value={upload.dateColumn} disabled><option>{upload.dateColumn}</option></select>
              </FormRow>
              {upload.hierarchical && selection && (
                <>
                  <FormRow label="Region">
                    <select value={String(selection.region)} disabled={busy}
                      onChange={(e) => onRegionChange(pick(upload.regions, e.target.value))}>
                      {upload.regions.map((r) => <option key={r} value={String(r)}>{r}</option>)}
                    </select>
                  </FormRow>
                  <FormRow label="SKU">
                    <select value={String(selection.sku)} disabled={busy}
                      onChange={(e) => update({ sku: pick(upload.skusByRegion[String(selection.region)], e.target.value) })}>
                      {(upload.skusByRegion[String(selection.region)] ?? []).map((s) => (
                        <option key={s} value={String(s)}>{s}</option>
                      ))}
                    </select>
                  </FormRow>
                  <FormRow label="Type">
                    <select value={String(selection.type)} disabled={busy}
                      onChange={(e) => update({ type: pick(upload.types, e.target.value) })}>
                      {upload.types.map((t) => <option key={t} value={String(t)}>{t}</option>)}
                    </select>
                  </FormRow>
                </>
              )}
              <FormRow label="Sales Column">
                <select value={upload.valueColumn} disabled><option>{upload.valueColumn}</option></select>
              </FormRow>
              <FormRow label="Time Frequency">
                <input className="input" value={dataResult?.timeFreq ?? 'not detected'} disabled readOnly />
              </FormRow>
            </div>
          )}
        </Card>
      </div>

      <Card title="Ingestion Summary" icon="gear" className="summary-card">
        <div className="summary-body">
          <Ring value={completeness} size={128} stroke={18} spinning={busy}
            label={dataResult ? `${fmt(completeness, 1)}%` : '–'} />
          <div className="summary-stats">
            <Stat label="Rows" value={dataResult ? rows.length : '–'} />
            <Stat label="Columns" value={dataResult ? dataResult.columns.length : '–'} />
            <Stat label="Missing values" value={dataResult ? dataResult.missingCount : '–'} warn={dataResult?.missingCount > 0} />
            <Stat label="Completeness" value={dataResult ? `${fmt(completeness, 1)}%` : '–'} />
          </div>
          <button className="button primary lg" disabled={!dataResult || busy} onClick={onNext}>
            Continue to Data Cleaning <Icon name="arrowRight" size={18} />
          </button>
        </div>
      </Card>

      {dataResult && <DataPreview dataResult={dataResult} />}
    </>
  )
}

function Stat({ label, value, warn }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className={`stat-value ${warn ? 'warn' : ''}`}>{value}</span>
    </div>
  )
}

function DataPreview({ dataResult }) {
  const [pageSize, setPageSize] = useState(10)
  const [page, setPage] = useState(0)
  useEffect(() => setPage(0), [dataResult])

  const { rows, columns } = dataResult
  const pageCount = Math.max(1, Math.ceil(rows.length / pageSize))
  const visible = rows.slice(page * pageSize, page * pageSize + pageSize)

  return (
    <Card title="Data Preview" icon="table">
      <div className="table-wrap">
        <table className="data-table">
          <thead><tr>{columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>
            {visible.map((row, i) => (
              <tr key={page * pageSize + i}>
                {columns.map((c) => (
                  <td key={c} className={typeof row[c] === 'number' ? 'num' : ''}>
                    {row[c] === null ? <span className="muted">NaN</span> : typeof row[c] === 'number' ? fmt(row[c], 4) : row[c]}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="pagination">
        <label>
          Rows per page{' '}
          <select value={pageSize} onChange={(e) => { setPageSize(Number(e.target.value)); setPage(0) }}>
            {PAGE_SIZES.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </label>
        <span>{page * pageSize + 1}–{Math.min(rows.length, (page + 1) * pageSize)} of {rows.length}</span>
        <button className="button secondary" disabled={page === 0} onClick={() => setPage(page - 1)}>‹ Prev</button>
        <button className="button secondary" disabled={page >= pageCount - 1} onClick={() => setPage(page + 1)}>Next ›</button>
      </div>
    </Card>
  )
}
