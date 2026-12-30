@echo off
setlocal EnableExtensions DisableDelayedExpansion

for %%I in ("%~dp0..") do set "REPO_ROOT=%%~fI"
set "VENV_PYTHON=%REPO_ROOT%\.venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo [Izvor] Virtual environment not found at "%VENV_PYTHON%".
    echo [Izvor] Create it first:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    exit /b 1
)

"%VENV_PYTHON%" -u "%REPO_ROOT%\scripts\start_server.py" %*
exit /b %ERRORLEVEL%
