// Multi-select rendered as toggle chips (replacement for st.multiselect).
export default function ChipSelect({ options, value, onChange, disabled, highlight = [] }) {
  const toggle = (opt) =>
    onChange(value.includes(opt) ? value.filter((v) => v !== opt) : [...value, opt])

  return (
    <div className="chips">
      {options.map((opt) => (
        <button
          type="button"
          key={opt}
          className={`chip ${value.includes(opt) ? 'selected' : ''} ${highlight.includes(opt) ? 'suggested' : ''}`}
          aria-pressed={value.includes(opt)}
          disabled={disabled}
          onClick={() => toggle(opt)}
          title={highlight.includes(opt) ? 'Suggested by the model selection algorithm' : undefined}
        >
          {value.includes(opt) ? '✓ ' : ''}{opt}
        </button>
      ))}
    </div>
  )
}
