import { api } from '../api.js'
import ChipSelect from './ChipSelect.jsx'

export default function Sidebar({ upload, selection, onUpload, onSelectionChange, busy }) {
  const update = (patch) => onSelectionChange({ ...selection, ...patch })

  const onRegionChange = (region) => {
    // SKU list depends on region, as in the Streamlit sidebar
    const skus = upload.skusByRegion[String(region)] ?? []
    update({ region, sku: skus.includes(selection.sku) ? selection.sku : skus[0] })
  }

  // Selects post string values; map them back to the original (possibly numeric) option
  const pick = (options, value) => options.find((o) => String(o) === value)

  return (
    <aside className="sidebar">
      <img src="/images/logo.png" alt="Forecast Analysis logo" className="logo" />

      <h3>Sample data template</h3>
      <a className="button secondary block" href={api.templateUrl} download="data_template.csv">
        📥 Download Data Template
      </a>

      <h3>🔼 Upload Data</h3>
      <label className="file-drop">
        <input
          type="file"
          accept=".csv"
          disabled={busy}
          onChange={(e) => {
            const file = e.target.files?.[0]
            if (file) onUpload(file)
            e.target.value = ''
          }}
        />
        <span>Upload a CSV file containing time series data</span>
        <small>Click to browse (.csv)</small>
      </label>

      {upload && (
        <>
          <div className="alert success">Data uploaded successfully!</div>

          <h3>📅 Column Selection</h3>
          <Field label="Date Column">
            <select value={upload.dateColumn} disabled><option>{upload.dateColumn}</option></select>
          </Field>

          {upload.hierarchical && selection && (
            <>
              <Field label="Select Region">
                <select value={String(selection.region)} disabled={busy}
                  onChange={(e) => onRegionChange(pick(upload.regions, e.target.value))}>
                  {upload.regions.map((r) => <option key={r} value={String(r)}>{r}</option>)}
                </select>
              </Field>
              <Field label="Select SKU">
                <select value={String(selection.sku)} disabled={busy}
                  onChange={(e) => update({ sku: pick(upload.skusByRegion[String(selection.region)], e.target.value) })}>
                  {(upload.skusByRegion[String(selection.region)] ?? []).map((s) => (
                    <option key={s} value={String(s)}>{s}</option>
                  ))}
                </select>
              </Field>
              <Field label="Select Type">
                <select value={String(selection.type)} disabled={busy}
                  onChange={(e) => update({ type: pick(upload.types, e.target.value) })}>
                  {upload.types.map((t) => <option key={t} value={String(t)}>{t}</option>)}
                </select>
              </Field>
            </>
          )}

          <Field label="Sales Column">
            <select value={upload.valueColumn} disabled><option>{upload.valueColumn}</option></select>
          </Field>

          {upload.featureOptions.length > 0 && selection && (
            <Field label="Select Features Column">
              <ChipSelect
                options={upload.featureOptions}
                value={selection.features}
                disabled={busy}
                onChange={(features) => update({ features })}
              />
            </Field>
          )}
        </>
      )}
    </aside>
  )
}

function Field({ label, children }) {
  return (
    <div className="field">
      <span className="field-label">{label}</span>
      {children}
    </div>
  )
}
