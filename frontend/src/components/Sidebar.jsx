import Icon, { BrandMark } from './Icon.jsx'

export default function Sidebar({ pages, active, onNavigate, done = {} }) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <BrandMark size={44} />
        <span className="brand-name">Forecast Analysis<br />System</span>
      </div>
      <nav className="nav" aria-label="Workflow">
        {pages.map((p, i) => (
          <button key={p.id} type="button" className={`nav-item ${active === p.id ? 'active' : ''}`}
            aria-current={active === p.id ? 'page' : undefined} onClick={() => onNavigate(p.id)}>
            <Icon name={p.icon} size={20} />
            <span className="nav-label">{p.label}</span>
            {done[p.id] && <span className="nav-done" title="Step completed"><Icon name="check" size={14} strokeWidth={2.6} /></span>}
            <span className="sr-only">Step {i + 1}</span>
          </button>
        ))}
      </nav>
    </aside>
  )
}
