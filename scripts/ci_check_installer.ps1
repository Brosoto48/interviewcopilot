$ErrorActionPreference = "Stop"

$setup = Join-Path $PWD "dist\InterviewCopilot_Setup.exe"
if (-not (Test-Path $setup)) { throw "Installer not found at $setup" }

$target = Join-Path $env:RUNNER_TEMP "installed-app"
if (Test-Path $target) { Remove-Item $target -Recurse -Force }

Write-Host "Installing to $target"
Start-Process -FilePath $setup -Wait -ArgumentList `
    "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/DIR=$target"

$installedExe = Join-Path $target "InterviewCopilot.exe"
if (-not (Test-Path $installedExe)) { throw "Installed exe missing at $installedExe" }

$env:QT_QPA_PLATFORM = "offscreen"
$env:INTERVIEWCOPILOT_DATA_DIR = Join-Path $env:RUNNER_TEMP "installed-data"
$report = Join-Path $env:RUNNER_TEMP "installed-self-test.json"
if (Test-Path $report) { Remove-Item $report -Force }

$proc = Start-Process -FilePath $installedExe `
    -ArgumentList "--self-test", "--self-test-output", $report `
    -Wait -PassThru
Write-Host "Installed app exit code: $($proc.ExitCode)"
if (Test-Path $report) { Get-Content $report }
if ($proc.ExitCode -ne 0) { throw "Installed app self-test failed (exit $($proc.ExitCode))" }

$uninstaller = Get-ChildItem $target -Filter "unins*.exe" | Select-Object -First 1
if (-not $uninstaller) { throw "Uninstaller missing in $target" }

Write-Host "Uninstalling"
Start-Process -FilePath $uninstaller.FullName -Wait -ArgumentList `
    "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"

# Inno's uninstaller relaunches itself from a temp copy and returns early, so
# wait (bounded) for the installed exe to actually disappear.
$deadline = (Get-Date).AddSeconds(90)
while ((Test-Path $installedExe) -and ((Get-Date) -lt $deadline)) {
    Start-Sleep -Milliseconds 500
}
if (Test-Path $installedExe) { throw "Uninstall left the app behind" }

Write-Host "Installer install -> run -> uninstall verified."
