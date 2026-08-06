param(
    [ValidateSet("M1", "M2", "M3", "M3.2", "M3.3", "M3.4", "M4", "M5", "M6")][string]$Method = "M1",
    [ValidateSet("raw", "softplus")][string]$AlphaConstraint = "raw",
    [int]$Iterations = 200000,
    [int]$Seed = 1234,
    [int]$SwitchIteration = 4000,
    [string]$ResultName = ""
)

$ErrorActionPreference = "Continue"
$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot
$condaExe = "D:\Anaconda\Scripts\conda.exe"
$scriptDir = Join-Path $projectRoot "src\deepstefan_tf2_compat"
if ([string]::IsNullOrWhiteSpace($ResultName)) {
    $ResultName = "inverse_iii_${Method}_${AlphaConstraint}_${Iterations}_cpu".ToLowerInvariant()
}
$resultDir = Join-Path $projectRoot "results\$ResultName"
$checkpointResult = Join-Path $workspaceRoot (".run_checkpoints\" + $ResultName)

New-Item -ItemType Directory -Force -Path $resultDir, $checkpointResult | Out-Null
$env:MPLBACKEND = "Agg"
$env:PYTHONUNBUFFERED = "1"
$env:DEEPSTEFAN_NITER = [string]$Iterations
$env:DEEPSTEFAN_SEED = [string]$Seed
$env:DEEPSTEFAN_METHOD = $Method
$env:DEEPSTEFAN_SWITCH_ITER = [string]$SwitchIteration
$env:DEEPSTEFAN_ALPHA_CONSTRAINT = $AlphaConstraint
$env:DEEPSTEFAN_RESULTS = $resultDir
$env:DEEPSTEFAN_CHECKPOINTS = $checkpointResult
$env:TF_ENABLE_ONEDNN_OPTS = "0"
$env:DEEPSTEFAN_SAVE_CHECKPOINT = "0"

$start = Get-Date
$exitCode = -1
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

@(
    "exit_code=$exitCode"
    "elapsed_seconds=$([math]::Round($elapsed.TotalSeconds, 3))"
    "iterations=$Iterations"
    "seed=$Seed"
    "device=CPU"
    "method=$Method"
    "switch_iteration=$SwitchIteration"
    "alpha_constraint=$AlphaConstraint"
    "optimizer=Adam"
    "learning_rate=1e-3 * 0.9^(global_step/1000)"
) | Set-Content -LiteralPath (Join-Path $resultDir "run_status.txt") -Encoding utf8

exit $exitCode
