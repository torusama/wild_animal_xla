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
        Write-Host '[WildTrack] Creating the local Python environment (first run)...'
        & python -m venv (Join-Path $projectRoot '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv. Install Python 3.11 or newer first.' }
    } else { throw 'Create the environment first with .\run.ps1 setup' }
}
$env:PYTHONPATH = Join-Path $projectRoot 'src'
$env:PYTHONUTF8 = '1'
Push-Location -LiteralPath $projectRoot
try {
    if ($Task -in @('app','setup')) {
        Write-Host "[WildTrack] Checking installed dependencies locally: $projectPython"
        $dependencyCheck = & $projectPython -X utf8 (Join-Path $projectRoot 'tools\check_requirements.py') requirements.txt
        if ($LASTEXITCODE -ne 0) {
            Write-Host ($dependencyCheck -join [Environment]::NewLine)
            Write-Host '[WildTrack] Installing missing/incompatible dependencies; existing compatible packages are reused.'
            Write-Host '[WildTrack] The first installation (including PyTorch) can take several minutes. The web server starts after it finishes.'
            & $projectPython -X utf8 -m pip --disable-pip-version-check install -r requirements.txt
            if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Close running WildTrack servers (Windows may lock cv2), check your network and rerun .\run.ps1.' }
        } else {
            Write-Host '[WildTrack] Dependencies are ready. Skipping installation.'
        }
    }
    switch ($Task) {
        'setup' { Write-Output 'WildTrack application dependencies are ready.' }
        'models' { & $projectPython -X utf8 -m wildtrack.model_assets @TaskArgs }
        'samples' { & $projectPython -X utf8 -m wildtrack.sample_assets @TaskArgs }
        'dataset' { & $projectPython -X utf8 -m wildtrack.dataset @TaskArgs }
        'app' {
            Write-Host '[WildTrack] Starting http://127.0.0.1:8502 (or the --port override).'
            Write-Host '[WildTrack] Startup verifies local models/demo media and downloads missing assets. Wait for "Application startup complete" before opening the web.'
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
