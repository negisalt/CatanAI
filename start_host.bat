@echo off
setlocal
set "NoDefaultCurrentDirectoryInExePath=1"
cd /d "%~dp0"
where py >nul 2>&1
if %errorlevel%==0 (
  py play_catan.py %*
) else (
  python play_catan.py %*
)
if errorlevel 1 pause
