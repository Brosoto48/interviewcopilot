$ErrorActionPreference = "Stop"

$exe = Join-Path $PWD "dist\InterviewCopilot\InterviewCopilot.exe"
if (-not (Test-Path $exe)) { throw "Packaged exe not found at $exe" }

# A frozen build must not depend on the interpreter that built it.
$env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
$env:PYTHONHOME = ""
$env:PYTHONPATH = ""
$env:QT_QPA_PLATFORM = "offscreen"
$env:INTERVIEWCOPILOT_DATA_DIR = Join-Path $env:RUNNER_TEMP "smoke-data"

$report = Join-Path $env:RUNNER_TEMP "self-test.json"
if (Test-Path $report) { Remove-Item $report -Force }

Write-Host "Running: $exe --self-test"
$proc = Start-Process -FilePath $exe `
    -ArgumentList "--self-test", "--self-test-output", $report `
    -Wait -PassThru
Write-Host "Exit code: $($proc.ExitCode)"

if (Test-Path $report) {
    Get-Content $report
} else {
    throw "Packaged exe wrote no self-test report to $report"
}

if ($proc.ExitCode -ne 0) { throw "Packaged exe self-test failed (exit $($proc.ExitCode))" }

$data = Get-Content $report -Raw | ConvertFrom-Json
if (-not $data.ok) { throw "Self-test report says ok is not true" }
Write-Host "Packaged exe self-test passed without Python on PATH (gui_pages=$($data.gui_pages))."
