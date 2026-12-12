# Korean text: console in UTF-8, files read as UTF-8 (Windows PowerShell 5.1 defaults to CP949)
chcp 65001 > $null
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$OutputEncoding = [Text.Encoding]::UTF8
# Experiment window: shows what is running and the newest results, refreshing every 3 s.
# Run:  powershell -NoExit -ExecutionPolicy Bypass -File scripts\watch.ps1
$root = Split-Path -Parent $PSScriptRoot
$runs = Join-Path $root "runs"
$Host.UI.RawUI.WindowTitle = "shopping-pref experiments"
while ($true) {
    Clear-Host
    Write-Host ("shopping-pref experiments   {0:HH:mm:ss}" -f (Get-Date)) -ForegroundColor Cyan
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'shopping-pref|src[\\/]' -and $_.CommandLine -match '\.py' -and $_.CommandLine -notmatch 'nano_server|mlflow|waitress|uvicorn|huey' }
    if ($procs) {
        Write-Host "`nRunning:" -ForegroundColor Yellow
        $procs | ForEach-Object { "  " + (($_.CommandLine -split 'src[\\/]')[-1]) }
    } else { Write-Host "`nRunning: nothing  ==>  GPU free - Nano Start 가능 (OK to press Start on the Nano page)" -ForegroundColor Green }
    $gpu = nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>$null
    Write-Host "GPU: $gpu"
    Write-Host "`nNewest result files (lines = calls):" -ForegroundColor Yellow
    Get-ChildItem $runs -Filter *.jsonl | Sort-Object LastWriteTime -Descending | Select-Object -First 8 | ForEach-Object {
        $n = (Get-Content $_.FullName -Encoding UTF8 | Measure-Object -Line).Lines
        "  {0:HH:mm:ss}  {1,5}  {2}" -f $_.LastWriteTime, $n, $_.Name
    }
    $log = Join-Path $runs "progress.log"
    if (Test-Path $log) {
        Write-Host "`nprogress.log (last 15 lines):" -ForegroundColor Yellow
        Get-Content $log -Tail 15 -Encoding UTF8 | ForEach-Object { "  $_" }
    }
    $cost = & (Join-Path $root ".venv\Scripts\python.exe") (Join-Path $root "scripts\cost.py") 2>$null
    if ($cost) { Write-Host "`n$cost" -ForegroundColor Cyan }
    $chk = Join-Path $runs "checks.log"
    if (Test-Path $chk) {
        Write-Host "`nRun checks (scripts/check_runs.py, last 8):" -ForegroundColor Yellow
        Get-Content $chk -Tail 8 -Encoding UTF8 | ForEach-Object {
            $c = if ($_ -match '\[(경고|오류)\]') { "Red" } elseif ($_ -match '\[(이슈|위험)\]') { "Magenta" } elseif ($_ -match '\[성과\]') { "Green" } else { "Gray" }
            Write-Host "  $_" -ForegroundColor $c
        }
    }
    Start-Sleep -Seconds 3
}
