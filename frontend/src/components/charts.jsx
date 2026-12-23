import {
  CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'

// Evenly spaced hues, similar to seaborn's "husl" palette used by the Streamlit app
export function palette(n) {
  return Array.from({ length: n }, (_, i) => `hsl(${Math.round((i * 360) / Math.max(n, 1) + 15)}, 70%, 45%)`)
}

export const fmt = (v, digits = 2) =>
  v === null || v === undefined || Number.isNaN(v) ? '–' : Number(v).toLocaleString(undefined, { maximumFractionDigits: digits })

export function ChartCard({ title, children, height = 320 }) {
  return (
    <div className="card">
      {title && <h3 className="card-title">{title}</h3>}
      <div style={{ width: '100%', height }}>
        <ResponsiveContainer>{children}</ResponsiveContainer>
      </div>
    </div>
  )
}

// Simple date-indexed line chart. `lines` = [{ key, name, color, dashed? }]
export function TimeLineChart({ data, lines, yLabel, height, title }) {
  return (
    <ChartCard title={title} height={height}>
      <LineChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 8 }}>
        <CartesianGrid strokeDasharray="4 4" stroke="var(--grid)" />
        <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={24} />
        <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => fmt(v, 1)}
          label={yLabel ? { value: yLabel, angle: -90, position: 'insideLeft', fontSize: 12 } : undefined} />
        <Tooltip formatter={(v) => fmt(v)} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {lines.map((l) => (
          <Line key={l.key} type="monotone" dataKey={l.key} name={l.name} stroke={l.color}
            strokeWidth={l.width ?? 2} strokeDasharray={l.dashed ? '6 4' : undefined}
            dot={false} connectNulls={false} isAnimationActive={false} />
        ))}
      </LineChart>
    </ChartCard>
  )
}
