import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import net from 'node:net'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

// In development the FastAPI backend (uvicorn api:app --port 8000) is proxied,
// so the frontend can call /api/* on its own origin.
// Static images (logo, favicon) are served by Vite itself from public/images.
// 127.0.0.1 rather than localhost: Node may resolve localhost to ::1 while uvicorn listens on IPv4 only.
const BACKEND_HOST = '127.0.0.1'
const BACKEND_PORT = 8000
const BACKEND = `http://${BACKEND_HOST}:${BACKEND_PORT}`

const PROJECT_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')

function isPortOpen(port, host) {
  return new Promise((resolve) => {
    const socket = net.connect({ port, host })
    socket.once('connect', () => { socket.end(); resolve(true) })
    socket.once('error', () => resolve(false))
  })
}

// Use the project's virtualenv when present, otherwise whatever python is on PATH.
function pythonExecutable() {
  const candidates = process.platform === 'win32'
    ? [path.join(PROJECT_ROOT, '.venv', 'Scripts', 'python.exe')]
    : [path.join(PROJECT_ROOT, '.venv', 'bin', 'python')]
  return candidates.find((p) => existsSync(p)) ?? 'python'
}

// Starts the FastAPI backend together with `npm run dev`, unless one is already listening.
function autoStartBackend() {
  let child = null
  return {
    name: 'auto-start-backend',
    apply: 'serve',
    async configureServer() {
      if (await isPortOpen(BACKEND_PORT, BACKEND_HOST)) {
        console.log(`[backend] already running on ${BACKEND}`)
        return
      }
      const python = pythonExecutable()
      console.log(`[backend] starting: ${python} -m uvicorn api:app --port ${BACKEND_PORT}`)
      child = spawn(python, ['-m', 'uvicorn', 'api:app', '--host', BACKEND_HOST, '--port', String(BACKEND_PORT)], {
        cwd: PROJECT_ROOT,
        stdio: 'inherit',
      })
      child.on('exit', (code) => {
        if (code) console.error(`[backend] exited with code ${code}`)
        child = null
      })
      const stop = () => { if (child) child.kill() }
      process.once('exit', stop)
      process.once('SIGINT', () => { stop(); process.exit() })
      process.once('SIGTERM', () => { stop(); process.exit() })
    },
  }
}

export default defineConfig({
  plugins: [react(), autoStartBackend()],
  server: {
    port: 5173,
    proxy: {
      '/api': BACKEND,
    },
  },
})
