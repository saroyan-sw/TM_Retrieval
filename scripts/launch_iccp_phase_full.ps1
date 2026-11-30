param(
    [int]$Workers = 16,
    [string]$Output = 'runs/iccp2017_phase_full'
)

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$outputPath = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $Output))
$workspacePath = [System.IO.Path]::GetFullPath($projectRoot).TrimEnd('\') + '\'
if (-not $outputPath.StartsWith($workspacePath, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Output must stay inside the project workspace.'
}
if ($Workers -lt 1 -or 65536 % $Workers -ne 0 -or (65536 / $Workers) % 32 -ne 0) {
    throw 'Workers must divide 65536 into 32-detector-aligned regions.'
}
if (-not (Test-Path -LiteralPath (Join-Path $outputPath 'protocol.json'))) {
    throw 'Initialize the output with one verified tile before launching workers.'
}
$launchFile = Join-Path $outputPath 'launch.json'
if (Test-Path -LiteralPath $launchFile) {
    throw 'This output already has a launch record. Inspect it before launching again.'
}
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$partition = [int](65536 / $Workers)
$jobs = @()
for ($index = 0; $index -lt $Workers; $index++) {
    $first = $index * $partition
    $last = ($index + 1) * $partition
    $process = Start-Process -FilePath $python -ArgumentList @(
        'scripts/run_iccp_phase_full.py', '--start', "$first", '--stop', "$last",
        '--output', $Output
    ) -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
      -RedirectStandardOutput (Join-Path $outputPath ("worker_{0:D2}.out" -f $index)) `
      -RedirectStandardError (Join-Path $outputPath ("worker_{0:D2}.err" -f $index))
    $jobs += [pscustomobject]@{ worker = $index; start = $first; stop = $last; pid = $process.Id }
}
$jobs | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $launchFile -Encoding UTF8
$jobs | Format-Table -AutoSize
