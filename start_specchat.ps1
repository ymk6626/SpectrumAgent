$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

if ([string]::IsNullOrWhiteSpace($env:PYTHONPATH)) {
    $env:PYTHONPATH = "$projectRoot\src"
} else {
    $env:PYTHONPATH = "$projectRoot\src;$env:PYTHONPATH"
}

conda run --no-capture-output -n CALF python -u -m uvicorn specchat_app.server:app --host 127.0.0.1 --port 8080 --reload --reload-dir src --reload-dir config
