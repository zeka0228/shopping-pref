# Local experiment dashboard: http://localhost:5000  (local only, no account)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$Host.UI.RawUI.WindowTitle = "MLflow UI (http://localhost:5000)"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
& "$root\.venv\Scripts\mlflow.exe" ui --backend-store-uri "sqlite:///$($root -replace '\\','/')/mlflow.db" --host 127.0.0.1 --port 5000
