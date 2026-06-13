@echo off
REM Operon PDK v0.1 - run the diagnostic demo.
setlocal
set HERE=%~dp0

REM Prefer python on PATH; fall back to the per-user winget install location.
set PY=python
where python >nul 2>nul || set PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe

"%PY%" "%HERE%examples\diagnose_demo.py"
echo.
pause
