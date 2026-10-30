import { useCallback, useRef, useState } from 'react'
import { api } from './api.js'
import Sidebar from './components/Sidebar.jsx'
import DataDisplay from './tabs/DataDisplay.jsx'
import MissingHandling from './tabs/MissingHandling.jsx'
import AnomalyHandling from './tabs/AnomalyHandling.jsx'
import StatisticalAnalysis from './tabs/StatisticalAnalysis.jsx'
import Forecasting from './tabs/Forecasting.jsx'
import Dashboard from './tabs/Dashboard.jsx'

const TABS = [
  { id: 'data', label: 'Data Display', icon: '🗄️' },
  { id: 'missing', label: 'Missing Handling', icon: '🛠️' },
  { id: 'anomaly', label: 'Anomaly Handling', icon: '🧹' },
  { id: 'stats', label: 'Statistical Analysis', icon: '📊' },
  { id: 'forecast', label: 'Forecasting', icon: '📈' },
  { id: 'dashboard', label: 'Dashboard', icon: '🧭' },
]

function defaultSelection(info) {
  if (!info.hierarchical) return { features: [] }
  const region = info.regions[0]
  return { region, sku: info.skusByRegion[String(region)]?.[0], type: info.types[0], features: [] }
}

export default function App() {
  const [activeTab, setActiveTab] = useState('data')
  const [upload, setUpload] = useState(null)
  const [selection, setSelection] = useState(null)
  const [dataResult, setDataResult] = useState(null)
  const [missingMethod, setMissingMethod] = useState('Mean')
  const [missingResult, setMissingResult] = useState(null)
  const [anomalyStrategy, setAnomalyStrategy] = useState('Do Nothing')
  const [anomalyResult, setAnomalyResult] = useState(null)
  // Bumped whenever the cleaned data changes, so analysis / forecasting know to refresh
  const [cleanedVersion, setCleanedVersion] = useState(0)
  // Each forecast run is saved as a transaction (uploaded data x scenario); the Dashboard opens on it
  const [forecastVersion, setForecastVersion] = useState(0)
  const [currentTransactionId, setCurrentTransactionId] = useState(null)
  const handleForecastResult = useCallback((res) => {
    if (!res) return
    setCurrentTransactionId(res.transaction?.transactionId ?? null)
    setForecastVersion((v) => v + 1)
  }, [])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  // Ignore responses from pipeline runs that have been superseded by a newer one
  const runId = useRef(0)

  // select -> missing -> anomaly, mirroring how each Streamlit tab consumed the previous one
  const runPipeline = useCallback(async (from, { sessionId, sel, method, strategy }) => {
    const id = ++runId.current
    const current = () => id === runId.current
    setBusy(true)
    setError(null)
    try {
      if (from === 'select') {
        const res = await api.select({ sessionId, ...sel })
        if (!current()) return
        setDataResult(res)
      }
      if (from === 'select' || from === 'missing') {
        const res = await api.missing(sessionId, method)
        if (!current()) return
        setMissingResult(res)
      }
      const res = await api.anomaly(sessionId, strategy)
      if (!current()) return
      setAnomalyResult(res)
      setCleanedVersion((v) => v + 1)
    } catch (e) {
      if (current()) setError(e.message)
    } finally {
      if (current()) setBusy(false)
    }
  }, [])

  const handleUpload = async (file) => {
    setError(null)
    setBusy(true)
    try {
      const info = await api.upload(file)
      const sel = defaultSelection(info)
      setUpload(info)
      setSelection(sel)
      setDataResult(null)
      setMissingResult(null)
      setAnomalyResult(null)
      await runPipeline('select', { sessionId: info.sessionId, sel, method: missingMethod, strategy: anomalyStrategy })
    } catch (e) {
      setError(e.message)
      setBusy(false)
    }
  }

  const handleSelection = (sel) => {
    setSelection(sel)
    runPipeline('select', { sessionId: upload.sessionId, sel, method: missingMethod, strategy: anomalyStrategy })
  }

  const handleMissingMethod = (method) => {
    setMissingMethod(method)
    runPipeline('missing', { sessionId: upload.sessionId, method, strategy: anomalyStrategy })
  }

  const handleAnomalyStrategy = (strategy) => {
    setAnomalyStrategy(strategy)
    runPipeline('anomaly', { sessionId: upload.sessionId, strategy })
  }

  const sessionId = upload?.sessionId
  const valueColumn = upload?.valueColumn

  return (
    <div className="layout">
      <Sidebar
        upload={upload}
        selection={selection}
        onUpload={handleUpload}
        onSelectionChange={handleSelection}
        busy={busy}
      />
      <main className="main">
        <header className="page-header">
          <h1>Time Series Forecasting System</h1>
          <p>
            This app allows you to upload a time series dataset, clean the data, visualize decomposition and
            forecast future demand or Sales using models like Statistical, ML and DL.
          </p>
        </header>

        <nav className="tabs" role="tablist">
          {TABS.map((t) => (
            <button
              key={t.id}
              role="tab"
              aria-selected={activeTab === t.id}
              className={`tab ${activeTab === t.id ? 'active' : ''}`}
              onClick={() => setActiveTab(t.id)}
            >
              <span aria-hidden="true">{t.icon}</span> {t.label}
            </button>
          ))}
          {busy && <span className="busy-indicator"><span className="spinner" /> Processing…</span>}
        </nav>

        {error && <div className="alert error">⚠️ {error}</div>}

        <section className="tab-panel">
          {activeTab === 'dashboard' && (
            <Dashboard
              currentTransactionId={currentTransactionId}
              refreshKey={`${cleanedVersion}:${forecastVersion}`}
              onOpenForecasting={() => setActiveTab('forecast')}
            />
          )}
          {activeTab === 'data' && <DataDisplay dataResult={dataResult} />}
          {activeTab === 'missing' && (
            <MissingHandling
              result={missingResult}
              method={missingMethod}
              onMethodChange={handleMissingMethod}
              valueColumn={valueColumn}
              disabled={busy}
            />
          )}
          {activeTab === 'anomaly' && (
            <AnomalyHandling
              result={anomalyResult}
              strategy={anomalyStrategy}
              onStrategyChange={handleAnomalyStrategy}
              valueColumn={valueColumn}
              disabled={busy}
            />
          )}
          {/* Kept mounted so results survive switching tabs; they refetch when cleanedVersion changes */}
          <div hidden={activeTab !== 'stats'}>
            <StatisticalAnalysis
              sessionId={sessionId}
              version={anomalyResult ? cleanedVersion : 0}
              active={activeTab === 'stats'}
              valueColumn={valueColumn}
            />
          </div>
          <div hidden={activeTab !== 'forecast'}>
            <Forecasting
              sessionId={sessionId}
              version={anomalyResult ? cleanedVersion : 0}
              active={activeTab === 'forecast'}
              onResult={handleForecastResult}
            />
          </div>
        </section>
      </main>
    </div>
  )
}
