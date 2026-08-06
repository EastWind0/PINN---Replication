param(
    [int]$Iterations = 40000,
    [int]$Seed = 1234,
    [string]$ResultName = "original_baseline"
)

$ErrorActionPreference = "Continue"
$projectRoot = Split-Path -Parent $PSScriptRoot
$condaExe = "D:\Anaconda\Scripts\conda.exe"
$scriptDir = Join-Path $projectRoot "src\deepstefan_tf2_compat"
$resultDir = Join-Path $projectRoot "results\$ResultName"
$checkpointTemp = Join-Path "E:\tmp" ("deepstefan_checkpoints_" + $ResultName)
$checkpointResult = Join-Path $resultDir "checkpoints"

New-Item -ItemType Directory -Force -Path $resultDir, $checkpointTemp, $checkpointResult | Out-Null

$env:MPLBACKEND = "Agg"
$env:DEEPSTEFAN_NITER = [string]$Iterations
$env:DEEPSTEFAN_SEED = [string]$Seed
$env:DEEPSTEFAN_RESULTS = $resultDir
$env:DEEPSTEFAN_CHECKPOINTS = $checkpointTemp
$env:TF_ENABLE_ONEDNN_OPTS = "0"

$start = Get-Date
Push-Location $scriptDir
try {
    & $condaExe run -n Virtual_Metrology python ".\Stefan1D_2P_inverse_III.py" 2>&1 |
        Tee-Object -FilePath (Join-Path $resultDir "train.log")
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
$elapsed = (Get-Date) - $start

if ($exitCode -eq 0) {
    Get-ChildItem -LiteralPath $checkpointTemp -File |
        Copy-Item -Destination $checkpointResult -Force
}

@(
    "exit_code=$exitCode"
    "elapsed_seconds=$([math]::Round($elapsed.TotalSeconds, 3))"
    "iterations=$Iterations"
    "seed=$Seed"
) | Set-Content -LiteralPath (Join-Path $resultDir "run_status.txt") -Encoding utf8

exit $exitCode
