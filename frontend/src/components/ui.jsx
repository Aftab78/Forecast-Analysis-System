import Icon from './Icon.jsx'

export function Card({ title, icon, actions, className = '', children }) {
  return (
    <section className={`card ${className}`}>
      {(title || icon || actions) && (
        <header className="card-head">
          {title && <h3 className="card-title">{title}</h3>}
          <div className="card-head-end">
            {actions}
            {icon && <Icon name={icon} size={22} className="card-icon" />}
          </div>
        </header>
      )}
      {children}
    </section>
  )
}

// KPI tile with optional subtitle and delta (▲ / ▼)
export function Kpi({ label, sub, value, delta, deltaGood, note }) {
  const up = delta !== undefined && delta !== null && delta >= 0
  const good = deltaGood ?? up
  return (
    <div className="kpi-tile">
      <span className="kpi-tile-label">{label}</span>
      {sub && <span className="kpi-tile-sub">{sub}</span>}
      <span className="kpi-tile-value">{value}</span>
      {delta !== undefined && delta !== null && (
        <span className={`kpi-tile-delta ${good ? 'good' : 'bad'}`}>{up ? '▲' : '▼'} {Math.abs(delta).toFixed(1)}%</span>
      )}
      {note && <span className="kpi-tile-note">{note}</span>}
    </div>
  )
}

// Circular progress ring. `value` 0–100; `spinning` animates an indeterminate arc.
export function Ring({ value = 0, size = 120, stroke = 16, label, spinning }) {
  const r = (size - stroke) / 2
  const c = 2 * Math.PI * r
  const pct = Math.max(0, Math.min(100, value))
  return (
    <div className={`ring ${spinning ? 'spinning' : ''}`} style={{ width: size, height: size }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--ring-track)" strokeWidth={stroke} />
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--brand)" strokeWidth={stroke}
          strokeDasharray={`${spinning ? c * 0.3 : (c * pct) / 100} ${c}`} strokeLinecap="butt"
          transform={`rotate(-90 ${size / 2} ${size / 2})`} className="ring-arc" />
      </svg>
      {label !== undefined && <span className="ring-label">{label}</span>}
    </div>
  )
}

// Underlined tab strip used at the top of a card (Model Configuration | Training Status …)
export function CardTabs({ tabs, value, onChange }) {
  return (
    <div className="card-tabs" role="tablist">
      {tabs.map((t) => (
        <button key={t.id} type="button" role="tab" aria-selected={value === t.id}
          className={`card-tab ${value === t.id ? 'active' : ''}`} onClick={() => onChange(t.id)}>
          {t.label}
        </button>
      ))}
    </div>
  )
}

// Vertical list of checkboxes (design's "Cleaning Operations" / "Feature Creation" lists)
export function CheckList({ options, value, onChange, disabled, highlight = [], columns = 1, renderLabel }) {
  const toggle = (opt) => onChange(value.includes(opt) ? value.filter((v) => v !== opt) : [...value, opt])
  return (
    <div className="check-list" style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}>
      {options.map((opt) => (
        <label key={opt} className={`check-item ${disabled ? 'disabled' : ''}`}>
          <input type="checkbox" checked={value.includes(opt)} disabled={disabled} onChange={() => toggle(opt)} />
          <span>{renderLabel ? renderLabel(opt) : opt}</span>
          {highlight.includes(opt) && <span className="tag suggested">Suggested</span>}
        </label>
      ))}
    </div>
  )
}

// Label on the left, control on the right (design's "Configuration" card)
export function FormRow({ label, children }) {
  return (
    <label className="form-row">
      <span className="form-row-label">{label}</span>
      <span className="form-row-control">{children}</span>
    </label>
  )
}

export function Status({ tone = 'good', children }) {
  return <span className={`status ${tone}`}>{children}</span>
}

export function Empty({ icon = 'database', children, action }) {
  return (
    <div className="empty">
      <Icon name={icon} size={30} />
      <div>{children}</div>
      {action}
    </div>
  )
}

export function Loading({ children }) {
  return <div className="loading"><span className="spinner" /> {children}</div>
}

export function ErrorBox({ children }) {
  return <div className="alert error"><Icon name="alert" size={18} /> <span>{children}</span></div>
}
