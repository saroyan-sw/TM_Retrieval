param(
    [string]$Output = 'runs/iccp2017_phase_full',
    [int]$TimeoutHours = 12
)

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$outputPath = Join-Path $projectRoot $Output
$tiles = Join-Path $outputPath 'tiles'
$deadline = (Get-Date).AddHours($TimeoutHours)
while ((Get-Date) -lt $deadline) {
    $count = (Get-ChildItem -LiteralPath $tiles -Filter '*.json' -ErrorAction SilentlyContinue | Measure-Object).Count
    if ($count -eq 2048) { break }
    Start-Sleep -Seconds 30
}
if ($count -ne 2048) {
    throw "Full phase calibration stopped at $count of 2048 tiles. Inspect worker logs."
}
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
Set-Location -LiteralPath $projectRoot
& $python scripts/run_iccp_phase_full.py --summarize-only --output $Output
if ($LASTEXITCODE -ne 0) { throw 'Summary regeneration failed.' }
& $python scripts/check_iccp_phase_full.py --output $Output --require-complete
if ($LASTEXITCODE -ne 0) { throw 'Full-camera verification failed.' }
& $python scripts/reconstruct_iccp_phase.py --calibration $Output --max-training-residual 0.4 --output runs/iccp2017_phase_images_filtered
if ($LASTEXITCODE -ne 0) { throw 'Filtered image reconstruction failed.' }
& $python scripts/reconstruct_iccp_phase.py --calibration $Output --output runs/iccp2017_phase_images_all
if ($LASTEXITCODE -ne 0) { throw 'Unfiltered image reconstruction failed.' }
Write-Output 'Full phase calibration, verification and both imaging arms completed.'
