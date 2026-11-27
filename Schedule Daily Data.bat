@echo off
rem Sets up a Windows scheduled task that downloads the day's candles
rem every weekday at 16:15 (after market close), so the 15-minute history keeps growing.
rem It only downloads market data (Yahoo, no account needed). It never places orders.
rem To remove it later: schtasks /Delete /TN "NSE Agent - Daily Data Fetch" /F
cd /d "%~dp0"
schtasks /Create /F /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 16:15 /TN "NSE Agent - Daily Data Fetch" /TR "cmd /c \"cd /d %~dp0 && python -W ignore -m nse_agent.yahoo_data >> market_data\fetch_log.txt 2>&1\""
if errorlevel 1 (
  echo Could not create the scheduled task.
) else (
  echo Done. Candles will be downloaded every weekday at 16:15 while this PC is on.
  echo The log is saved in market_data\fetch_log.txt
)
pause
