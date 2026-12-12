@echo off
rem Try RoomWatch on a Windows PC with its webcam, before moving to the Jetson.
cd /d "%~dp0"
if not exist .venv (
  echo Creating Python environment, first run takes a few minutes...
  python -m venv .venv || goto :error
  .venv\Scripts\python -m pip install -q --upgrade pip
  .venv\Scripts\python -m pip install -q -r requirements.txt || goto :error
)
if not exist config.yaml copy config.example.yaml config.yaml >nul
echo Dashboard: http://localhost:8080   (Ctrl+C to stop)
start "" http://localhost:8080
.venv\Scripts\python -m roomwatch --config config.yaml
goto :eof
:error
echo Setup failed. Make sure Python 3.10 or newer is installed and on PATH.
pause
