@echo off
rem Runs Finvisor on Windows without Docker for the app itself.
rem   run-windows.bat            start the backend and the website
rem   run-windows.bat evaluate   run both evaluations and save evaluation-results.txt
rem MongoDB must be running, and backend\.env must hold your API keys.
setlocal
cd /d "%~dp0"
if "%~1"=="backend" goto backend
set "PY=%~dp0venv\Scripts\python.exe"
set "LOG=%~dp0finvisor-backend.log"
set HF_HUB_DISABLE_XET=1
set PYTHONUTF8=1

if not exist "%PY%" (
  echo Creating the Python environment...
  py -3 -m venv venv || goto failed
)
if not exist backend\.env (
  copy backend\.env.example backend\.env >nul
  echo Add your API keys to backend\.env, then run this again.
  pause
  exit /b 1
)

fc /b backend\requirements.txt venv\installed-requirements.txt >nul 2>&1
if errorlevel 1 (
  echo Installing Python packages...
  "%PY%" -m pip install -q --timeout 60 --retries 10 -r backend\requirements.txt || goto failed
  copy /y backend\requirements.txt venv\installed-requirements.txt >nul
)
echo Checking the search models...
"%PY%" backend\search_models.py || goto failed

if "%~1"=="evaluate" goto evaluate

fc /b frontend\package-lock.json venv\installed-package-lock.json >nul 2>&1
if errorlevel 1 (
  echo Installing website packages...
  pushd frontend
  call npm ci --no-audit --no-fund --fetch-retries 5 --fetch-timeout 120000 || goto failed
  popd
  copy /y frontend\package-lock.json venv\installed-package-lock.json >nul
)

curl -s -o nul http://localhost:8002/health
if not errorlevel 1 (
  echo Something is already running on port 8002. Close the old backend window first.
  goto failed
)
if not exist venv\samples-loaded.txt (
  echo Loading the sample reports...
  "%PY%" backend\ingest.py || goto failed
  echo done > venv\samples-loaded.txt
)
rem Keep people signed in across restarts, unless .env sets its own key.
findstr /r /b "JWT_SECRET_KEY=." backend\.env >nul 2>&1
if errorlevel 1 (
  if not exist venv\sign-in-key.txt "%PY%" -c "import secrets; print(secrets.token_urlsafe(48))" > venv\sign-in-key.txt
  set /p JWT_SECRET_KEY=<venv\sign-in-key.txt
)
echo starting > "%LOG%"
start "Finvisor backend" cmd /k ""%~f0" backend"
curl -s -o nul http://localhost:5173
if errorlevel 1 (
  set "VITE_API_URL=http://localhost:8002"
  start "Finvisor website" /D "%~dp0frontend" cmd /k "npm run dev -- --port 5173 --strictPort"
)
echo Waiting for the backend...
set n=0
:wait
timeout /t 3 /nobreak >nul
curl -s -o nul http://localhost:8002/health
if not errorlevel 1 goto ready
findstr /c:"BACKEND STOPPED" "%LOG%" >nul 2>&1
if not errorlevel 1 goto stopped
set /a n+=1
if %n% lss 60 goto wait
:stopped
type "%LOG%"
goto failed

:ready
start "" http://localhost:5173
echo Finvisor is open at http://localhost:5173
echo To stop it, close the backend and website windows.
pause
exit /b 0

:evaluate
cd backend
echo Running the evaluations. This takes a few minutes and uses your API keys.
"%PY%" ingest.py > nul || goto failed
"%PY%" evaluate_retrieval.py > "%~dp0evaluation-results.txt" 2> "%~dp0finvisor-evaluation.log"
"%PY%" evaluate_answers.py >> "%~dp0evaluation-results.txt" 2>> "%~dp0finvisor-evaluation.log"
type "%~dp0evaluation-results.txt"
pause
exit /b 0

:failed
echo.
echo Stopped because of the problem above.
pause
exit /b 1

:backend
title Finvisor backend
cd backend
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo The backend is running in this window. Leave it open.
echo Its messages are saved in finvisor-backend.log
"%~dp0venv\Scripts\python.exe" -m uvicorn api:app --port 8002 > "%~dp0finvisor-backend.log" 2>&1
echo BACKEND STOPPED >> "%~dp0finvisor-backend.log"
type "%~dp0finvisor-backend.log"
