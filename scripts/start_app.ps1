# Launch LinguaDesk (FastAPI + bundled Vite React UI)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$PythonCmd = $env:PYTHON
if (-not $PythonCmd) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) {
        $PythonCmd = $cmd.Source
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        $PythonCmd = "py"
    } else {
        throw "Python 3.10+ not found in PATH. Set `$env:PYTHON or install Python."
    }
}

Write-Host "Starting LinguaDesk on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
& $PythonCmd -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
