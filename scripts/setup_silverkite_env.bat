@echo off
REM One-time setup of .venv-greykite, the separate Python 3.11 environment SilverKite runs in.
REM uv downloads Python 3.11 if it is not installed.
cd /d "%~dp0\.."
.venv\Scripts\python.exe -m pip install --quiet uv || goto :error
.venv\Scripts\python.exe -m uv venv --python 3.11 .venv-greykite || goto :error
.venv\Scripts\python.exe -m uv pip install --python .venv-greykite\Scripts\python.exe -r requirements_silverkite.txt || goto :error
.venv\Scripts\python.exe -m uv pip uninstall --python .venv-greykite\Scripts\python.exe osqp qdldl
.venv-greykite\Scripts\python.exe -I -c "import greykite.framework.templates.forecaster" || goto :error
echo SilverKite environment ready.
exit /b 0
:error
echo SilverKite environment setup failed.
exit /b 1
