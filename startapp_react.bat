@echo off
REM React interface: builds the frontend (first run only) and serves UI + API on http://localhost:8000
cd /d "%~dp0"
if not exist frontend\dist\index.html (
    pushd frontend
    call npm install
    call npm run build
    popd
)
set "PY=python"
if exist .venv\Scripts\python.exe set "PY=.venv\Scripts\python.exe"
"%PY%" -m uvicorn api:app --port 8000
