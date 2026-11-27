param(
    [ValidateSet('setup','models','samples','dataset','app','train','calibrate','test')]
    [string]$Task = 'app',
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$TaskArgs
)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$projectPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    if ($Task -in @('app','setup')) {
        & python -m venv (Join-Path $projectRoot '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv. Install Python 3.11 or newer first.' }
    } else { throw 'Create the environment first with .\run.ps1 setup' }
}
$env:PYTHONPATH = Join-Path $projectRoot 'src'
$env:PYTHONUTF8 = '1'
Push-Location -LiteralPath $projectRoot
try {
    # Cài lại thư viện khi file requirements duy nhất thay đổi.
    $requirementsStamp = (Get-FileHash -LiteralPath 'requirements.txt' -Algorithm SHA256).Hash
    $stampPath = Join-Path $projectRoot '.venv\wildtrack-app-requirements.sha256'
    $previousStamp = if (Test-Path -LiteralPath $stampPath) { (Get-Content -LiteralPath $stampPath -Raw).Trim() } else { '' }
    if ($Task -eq 'setup' -or ($Task -eq 'app' -and $previousStamp -ne $requirementsStamp)) {
        & $projectPython -X utf8 -m pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Close running WildTrack servers (Windows may lock cv2), check your network and rerun .\run.ps1 setup.' }
        Set-Content -LiteralPath $stampPath -Value $requirementsStamp -Encoding ascii
    }
    switch ($Task) {
        'setup' { Write-Output 'WildTrack application dependencies are ready.' }
        'models' { & $projectPython -X utf8 -m wildtrack.model_assets @TaskArgs }
        'samples' { & $projectPython -X utf8 -m wildtrack.sample_assets @TaskArgs }
        'dataset' { & $projectPython -X utf8 -m wildtrack.dataset @TaskArgs }
        'app' {
            $env:WILDTRACK_DEV_RELOAD = '1'
            & $projectPython -X utf8 -m uvicorn wildtrack.api:app --host 127.0.0.1 --port 8502 --reload --reload-dir src --timeout-graceful-shutdown 3 @TaskArgs
        }
        'train' { & $projectPython -X utf8 (Join-Path $projectRoot 'kaggle_job\train_convnext_probe.py') @TaskArgs }
        'calibrate' { & $projectPython -X utf8 (Join-Path $projectRoot 'kaggle_job\calibrate_convnext_unknown.py') @TaskArgs }
        'test' { & $projectPython -X utf8 -m unittest discover -s tests -v }
    }
    $taskExitCode = if ($Task -eq 'setup') { 0 } else { $LASTEXITCODE }
} finally { Pop-Location }
exit $taskExitCode
