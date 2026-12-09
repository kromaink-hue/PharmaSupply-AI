param([int]$Port = 8501)
$ErrorActionPreference = "Stop"
$projetApp = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonApp = Join-Path $projetApp ".venv-rag\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $pythonApp)) { throw "Environnement .venv-rag absent" }
Set-Location -LiteralPath $projetApp
& $pythonApp (Join-Path $PSScriptRoot "lancer.py") --port $Port
exit $LASTEXITCODE
