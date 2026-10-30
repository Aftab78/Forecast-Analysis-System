import { useEffect, useState } from 'react'
import { fmt } from '../components/charts.jsx'

const PAGE_SIZES = [5, 10, 25]

export default function DataDisplay({ dataResult }) {
  const [pageSize, setPageSize] = useState(10)
  const [page, setPage] = useState(0)

  useEffect(() => setPage(0), [dataResult])

  if (!dataResult) return <div className="alert info">📂 Please upload data using the sidebar.</div>

  const { rows, columns, timeFreq, missingCount } = dataResult
  const pageCount = Math.max(1, Math.ceil(rows.length / pageSize))
  const visible = rows.slice(page * pageSize, page * pageSize + pageSize)

  return (
    <>
      <h2>Data Display &amp; Visualization</h2>
      <div className="stat-row">
        <span className="pill">{rows.length} rows</span>
        <span className="pill">Frequency: {timeFreq ?? 'not detected'}</span>
        <span className={`pill ${missingCount ? 'warn' : ''}`}>Missing values: {missingCount}</span>
      </div>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>{columns.map((c) => <th key={c}>{c}</th>)}</tr>
          </thead>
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
    </>
  )
}
