@echo off
setlocal
set PROJECT_ROOT=%~dp0
cd /d %PROJECT_ROOT%

if "%PYTHONPATH%"=="" (
  set PYTHONPATH=%PROJECT_ROOT%src
) else (
  set PYTHONPATH=%PROJECT_ROOT%src;%PYTHONPATH%
)

conda run --no-capture-output -n CALF python -u -m uvicorn specchat_app.server:app --host 127.0.0.1 --port 8080 --reload --reload-dir src --reload-dir config
