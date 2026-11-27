param(
    [ValidateSet('setup','plan','download','review','finalize','app','train','evaluate','test')]
    [string]$Task = 'app',
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$TaskArgs
)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$projectPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'Create the environment first: python -m venv .venv'
}
$env:PYTHONPATH = Join-Path $projectRoot 'src'
$env:PYTHONUTF8 = '1'
Push-Location -LiteralPath $projectRoot
try {
    switch ($Task) {
        'setup' { & $projectPython -X utf8 -m pip install -r requirements-app.txt }
        'app' {
            $env:WILDTRACK_DEV_RELOAD = '1'
            & $projectPython -X utf8 -m uvicorn wildtrack.api:app --host 127.0.0.1 --port 8502 --reload --reload-dir src --timeout-graceful-shutdown 3 @TaskArgs
        }
        'train' { & $projectPython -X utf8 -m wildtrack.classification.train @TaskArgs }
        'evaluate' { & $projectPython -X utf8 -m wildtrack.classification.evaluate @TaskArgs }
        'test' { & $projectPython -X utf8 -m unittest discover -s tests -v }
        default { & $projectPython -X utf8 -m wildtrack.dataset $Task @TaskArgs }
    }
    $taskExitCode = $LASTEXITCODE
} finally { Pop-Location }
exit $taskExitCode
