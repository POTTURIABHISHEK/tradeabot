@echo off
cd /d "%~dp0"
python -m pip install -r nse_agent\requirements.txt
if errorlevel 1 (
  echo Dependency installation failed. Check your internet connection and Python setup.
  pause
  exit /b 1
)
start "NSE Paper Agent" cmd /k python -u -m nse_agent.webapp --port 8877
timeout /t 2 /nobreak >nul
start "" http://127.0.0.1:8877
