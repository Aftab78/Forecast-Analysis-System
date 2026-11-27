// Thin client for the FastAPI backend (api.py).

const BACKEND_DOWN =
  'Cannot reach the backend server on port 8000. It starts automatically with "npm run dev" ' +
  '(or startapp_react.bat) and may still be loading. Wait for "Application startup complete" in the terminal, then retry.'

async function request(path, options = {}) {
  let res
  try {
    res = await fetch(`/api${path}`, options)
  } catch {
    throw new Error(BACKEND_DOWN)
  }
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`
    let detail = null
    try {
      const body = await res.json()
      if (body.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      // response was not JSON
    }
    if (detail) message = detail
    // The Vite dev proxy answers 500/502/503/504 with an empty body when the backend is not running
    else if (res.status >= 500) message = BACKEND_DOWN
    throw new Error(message)
  }
  return res.json()
}

const postJson = (path, body) =>
  request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export const api = {
  templateUrl: '/api/template',
  forecastDownloadUrl: (sessionId) => `/api/forecast/download/${sessionId}`,

  upload(file) {
    const form = new FormData()
    form.append('file', file)
    return request('/upload', { method: 'POST', body: form })
  },
  select: (body) => postJson('/select', body),
  missing: (sessionId, method) => postJson('/missing', { sessionId, method }),
  anomaly: (sessionId, strategy) => postJson('/anomaly', { sessionId, strategy }),
  analysis: (sessionId) => request(`/analysis/${sessionId}`),
  correlation: (sessionId) => request(`/correlation/${sessionId}`),
  forecastOptions: (sessionId) => request(`/forecast/options/${sessionId}`),
  forecast: (sessionId, periods, models, testSize = 0, runId = null) =>
    postJson('/forecast', { sessionId, periods, models, testSize, runId }),
  forecastProgress: (sessionId) => request(`/forecast/progress/${sessionId}`),
  transactions: () => request('/transactions'),
  transactionDashboard: (transactionId) => request(`/transactions/${encodeURIComponent(transactionId)}/dashboard`),
}
