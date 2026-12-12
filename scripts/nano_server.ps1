# Korean text: console in UTF-8, files read as UTF-8 (Windows PowerShell 5.1 defaults to CP949)
chcp 65001 > $null
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$Host.UI.RawUI.WindowTitle = "nano_server (port 8765)"
& "$root\.venv\Scripts\python.exe" src\nano_server.py --reps 1
