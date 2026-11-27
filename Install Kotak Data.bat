@echo off
cd /d "%~dp0"
python -m pip install -r nse_agent\requirements-kotak.txt
if errorlevel 1 (
  echo Kotak SDK installation failed. Check your internet connection and Python setup.
  pause
  exit /b 1
)
echo Kotak read-only data SDK installed. Restart Start NSE Agent.bat, then connect from the dashboard.
pause
