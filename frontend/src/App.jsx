import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api.js'
import Icon from './components/Icon.jsx'
import Sidebar from './components/Sidebar.jsx'
import DataIngestion from './pages/DataIngestion.jsx'
import DataCleaning from './pages/DataCleaning.jsx'
import FeatureEngineering from './pages/FeatureEngineering.jsx'
import ModelExecution from './pages/ModelExecution.jsx'
import ModelEvaluation from './pages/ModelEvaluation.jsx'
import Explainability from './pages/Explainability.jsx'
import Dashboard from './tabs/Dashboard.jsx'

const PAGES = [
  { id: 'ingest', label: 'Data Ingestion', icon: 'ingest', crumb: 'Data Ingestion',
    title: 'Data Ingestion', subtitle: 'Import time series sales data and select the series to forecast' },
  { id: 'clean', label: 'Data Cleaning', icon: 'clean', crumb: 'Data Cleaning',
    title: 'Data Cleaning & Preprocessing', subtitle: 'Handle missing values and outliers before analysis and modelling' },
  { id: 'features', label: 'Feature Engineering', icon: 'feature', crumb: 'Feature Engineering',
    title: 'Feature Engineering', subtitle: 'Select exogenous features and explore trend, seasonality and lag structure' },
  { id: 'execute', label: 'Model Execution', icon: 'database', crumb: 'Model Execution',
    title: 'Model Execution', subtitle: 'Choose forecasting models and a horizon, then train and forecast' },
  { id: 'evaluate', label: 'Model Evaluation', icon: 'chart', crumb: 'Model Evaluation',
    title: 'Model Evaluation', subtitle: 'Compare model accuracy, bias and fit against actual demand' },
  { id: 'explain', label: 'Explainability', icon: 'pie', crumb: 'Result Explainability',
    title: 'Result Explainability', subtitle: 'Understand what drives the forecast and how the result was produced' },
  { id: 'tracking', label: 'Result Tracking', icon: 'tracking', crumb: 'Result Tracking',
    title: 'Result Tracking', subtitle: 'Review every saved forecast run (transaction) and its KPIs' },
]

function defaultSelection(info) {
  if (!info.hierarchical) return { features: [] }
  const region = info.regions[0]
  return { region, sku: info.skusByRegion[String(region)]?.[0], type: info.types[0], features: [] }
}

export default function App() {
  const [page, setPage] = useState('ingest')
  const [upload, setUpload] = useState(null)
  const [fileName, setFileName] = useState(null)
  const [selection, setSelection] = useState(null)
  const [dataResult, setDataResult] = useState(null)
  const [missingMethod, setMissingMethod] = useState('Mean')
  const [missingResult, setMissingResult] = useState(null)
  const [anomalyStrategy, setAnomalyStrategy] = useState('Do Nothing')
  const [anomalyResult, setAnomalyResult] = useState(null)
  // Bumped whenever the cleaned data changes, so analysis / forecasting know to refresh
  const [cleanedVersion, setCleanedVersion] = useState(0)
  // Latest forecast run (shared by Model Evaluation and Explainability)
  const [forecastResult, setForecastResult] = useState(null)
  const [forecastVersion, setForecastVersion] = useState(0)
  const handleForecastResult = useCallback((res) => {
    setForecastResult(res)
    if (res) setForecastVersion((v) => v + 1)
  }, [])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  // Ignore responses from pipeline runs that have been superseded by a newer one
  const runId = useRef(0)

  // select -> missing -> anomaly, each step consuming the previous one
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
      setFileName(file.name)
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
  const readyVersion = anomalyResult ? cleanedVersion : 0

  // Statistical analysis (Holt-Winters, decomposition, ACF/PACF) is used by two pages; fetch it lazily
  const [analysis, setAnalysis] = useState({ version: 0, data: null, loading: false, error: null })
  const needsAnalysis = page === 'features' || page === 'explain'
  useEffect(() => {
    if (!needsAnalysis || !sessionId || !readyVersion || analysis.version === readyVersion) return
    let cancelled = false
    setAnalysis((a) => ({ ...a, loading: true, error: null }))
    api.analysis(sessionId)
      .then((data) => { if (!cancelled) setAnalysis({ version: readyVersion, data, loading: false, error: null }) })
      .catch((e) => { if (!cancelled) setAnalysis((a) => ({ ...a, loading: false, error: e.message })) })
    return () => { cancelled = true }
  }, [needsAnalysis, sessionId, readyVersion, analysis.version])
  const analysisState = analysis.version === readyVersion ? analysis : { ...analysis, data: null }

  const current = PAGES.find((p) => p.id === page)
  const go = setPage
  const done = {
    ingest: Boolean(dataResult),
    clean: Boolean(anomalyResult),
    features: Boolean(analysisState.data),
    execute: Boolean(forecastResult),
    evaluate: Boolean(forecastResult),
  }

  return (
    <div className="layout">
      <Sidebar pages={PAGES} active={page} onNavigate={go} done={done} />
      <div className="main-col">
        <header className="topbar">
          <nav className="breadcrumb" aria-label="Breadcrumb">
            <button type="button" className="crumb-link" onClick={() => go('ingest')}>Home</button>
            <span className="crumb-sep">/</span>
            <span aria-current="page">{current.crumb}</span>
          </nav>
          <div className="topbar-end">
            {busy && <span className="busy-indicator"><span className="spinner" /> Processing…</span>}
            {fileName && <span className="file-chip" title="Uploaded file"><Icon name="ingest" size={15} /> {fileName}</span>}
            <span className="avatar" title="User"><Icon name="user" size={22} strokeWidth={0} className="filled" /></span>
          </div>
        </header>

        <main className="main">
          <header className="page-header">
            <h1>{current.title}</h1>
            <p>{current.subtitle}</p>
          </header>

          {error && <div className="alert error"><Icon name="alert" size={18} /> <span>{error}</span></div>}

          {page === 'ingest' && (
            <DataIngestion upload={upload} fileName={fileName} selection={selection} dataResult={dataResult}
              onUpload={handleUpload} onSelectionChange={handleSelection} busy={busy} onNext={() => go('clean')} />
          )}
          {page === 'clean' && (
            <DataCleaning dataResult={dataResult} missingResult={missingResult} anomalyResult={anomalyResult}
              missingMethod={missingMethod} anomalyStrategy={anomalyStrategy}
              onMissingMethod={handleMissingMethod} onAnomalyStrategy={handleAnomalyStrategy}
              valueColumn={valueColumn} busy={busy} onNext={() => go('features')} onBack={() => go('ingest')} />
          )}
          {page === 'features' && (
            <FeatureEngineering upload={upload} selection={selection} dataResult={dataResult}
              onSelectionChange={handleSelection} analysis={analysisState} ready={Boolean(readyVersion)}
              sessionId={sessionId} version={readyVersion}
              valueColumn={valueColumn} busy={busy} onNext={() => go('execute')} onBack={() => go('clean')} />
          )}
          {/* Kept mounted so the model selection and a running forecast survive page switches */}
          <div hidden={page !== 'execute'}>
            <ModelExecution sessionId={sessionId} version={readyVersion} active={page === 'execute'}
              onResult={handleForecastResult} refreshKey={forecastVersion}
              onNext={() => go('evaluate')} onBack={() => go('clean')} />
          </div>
          {page === 'evaluate' && (
            <ModelEvaluation result={forecastResult} sessionId={sessionId} onRun={() => go('execute')}
              onNext={() => go('explain')} />
          )}
          {page === 'explain' && (
            <Explainability result={forecastResult} analysis={analysisState} sessionId={sessionId}
              ready={Boolean(readyVersion)} onRun={() => go('execute')} onNext={() => go('tracking')} />
          )}
          {page === 'tracking' && (
            <Dashboard
              currentTransactionId={forecastResult?.transaction?.transactionId ?? null}
              refreshKey={`${cleanedVersion}:${forecastVersion}`}
              onOpenForecasting={() => go('execute')}
            />
          )}
        </main>
      </div>
    </div>
  )
}
