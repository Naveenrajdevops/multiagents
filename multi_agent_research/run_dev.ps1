$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$modelPath = Join-Path $PSScriptRoot "models\ranker.joblib"
if (-not (Test-Path $modelPath)) {
    Write-Host "[dev] models/ranker.joblib not found. Training model..." -ForegroundColor Yellow
    python train_model.py
    if ($LASTEXITCODE -ne 0) {
        throw "Model training failed."
    }
}

Write-Host ""
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host "  Multi Agent Assistant (Dev Server)" -ForegroundColor White
Write-Host "  http://multi-agent-assistant.localhost:8000/" -ForegroundColor Green
Write-Host "  http://localhost:8000/" -ForegroundColor Green
Write-Host "===============================================" -ForegroundColor Cyan
Write-Host ""

python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
