import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In development the FastAPI backend (uvicorn api:app --port 8000) is proxied,
// so the frontend can call /api/* on its own origin.
// Static images (logo, favicon) are served by Vite itself from public/images.
// 127.0.0.1 rather than localhost: Node may resolve localhost to ::1 while uvicorn listens on IPv4 only.
const BACKEND = 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': BACKEND,
    },
  },
})
