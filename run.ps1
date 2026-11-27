param(
    [ValidateSet('setup','models','samples','dataset','app','train','calibrate','test')]
    [string]$Task = 'app',
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$TaskArgs
)
$ErrorActionPreference = 'Stop'

# Keep subprocess output visible while showing activity during otherwise silent work.
function Invoke-WildTrackProcess {
    param(
        [string]$Executable,
        [string[]]$ProcessArgs,
        [string]$Activity,
        [switch]$WebServer
    )
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $Executable
    # Windows PowerShell 5.1 has no ProcessStartInfo.ArgumentList.
    $quotedArgs = foreach ($argument in $ProcessArgs) {
        '"' + ($argument -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
    }
    $info.Arguments = $quotedArgs -join ' '
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $info.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $info
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    $nextHeartbeat = 10
    $ready = $false
    $announced = $false
    $webUrl = $null
    $startupFailed = $false
    $started = $false
    $frames = @('|', '/', '-', '\')
    $frame = 0
    Write-Host "[WildTrack] $Activity..."
    try {
        [void]$process.Start()
        $started = $true
        $readers = @($process.StandardOutput, $process.StandardError)
        $pending = @($readers[0].ReadLineAsync(), $readers[1].ReadLineAsync())
        while (-not $process.HasExited -or $null -ne $pending[0] -or $null -ne $pending[1]) {
            for ($stream = 0; $stream -lt 2; $stream++) {
                # Drain both pipes without blocking on a quiet stdout/stderr stream.
                $drained = 0
                while ($null -ne $pending[$stream] -and $pending[$stream].IsCompleted -and $drained -lt 100) {
                    $line = $pending[$stream].GetAwaiter().GetResult()
                    if ($null -eq $line) {
                        $pending[$stream] = $null
                        break
                    }
                    $pending[$stream] = $readers[$stream].ReadLineAsync()
                    $drained++
                    if ($WebServer -and $line -match 'Uvicorn running on (https?://\S+)') {
                        # The reload supervisor announces its socket before app startup.
                        $webUrl = $Matches[1]
                        continue
                    }
                    if ($WebServer -and $line -match 'Waiting for application startup') {
                        $ready = $false
                        $announced = $false
                        $clock.Restart()
                        $nextHeartbeat = 10
                    }
                    Write-Host $line
                    if ($WebServer -and $line -match 'Application startup complete') {
                        $ready = $true
                    }
                    if ($WebServer -and $line -match 'Application startup failed|^ERROR:\s+(?:Error loading ASGI app|.*\[(?:Errno|WinError) \d+\])') {
                        $startupFailed = $true
                    }
                }
            }
            if ($ready -and $null -ne $webUrl -and -not $announced) {
                Write-Progress -Id 1 -Activity $Activity -Completed
                Write-Host "[WildTrack] READY - Models loaded and startup complete. Open $webUrl" -ForegroundColor Green
                Write-Host '[WildTrack] Press Ctrl+C to stop the server.'
                $announced = $true
            }
            if ($startupFailed) { throw 'Server startup failed. See the error above, fix it and rerun .\run.ps1.' }
            if (-not $ready) {
                $elapsed = [int]$clock.Elapsed.TotalSeconds
                Write-Progress -Id 1 -Activity $Activity -Status "$($frames[$frame % 4]) Working - $elapsed s elapsed"
                $frame++
                if ($elapsed -ge $nextHeartbeat) {
                    Write-Host "[WildTrack] Still working: $Activity ($elapsed s elapsed). Please wait..."
                    $nextHeartbeat = $elapsed + 10
                }
            }
            Start-Sleep -Milliseconds 100
        }
        $process.WaitForExit()
        return $process.ExitCode
    } finally {
        Write-Progress -Id 1 -Activity $Activity -Completed
        # Ctrl+C also reaches the console child. Give it time to shut down first.
        if ($started -and -not $process.HasExited -and -not $process.WaitForExit(3000)) {
            & "$env:SystemRoot\System32\taskkill.exe" /PID $process.Id /T /F 2>$null | Out-Null
        }
        $process.Dispose()
    }
}

$projectRoot = $PSScriptRoot
$projectPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
if (-not (Test-Path -LiteralPath $projectPython)) {
    if ($Task -in @('app','setup')) {
        $venvExit = Invoke-WildTrackProcess -Executable (Get-Command python -ErrorAction Stop).Source -ProcessArgs @('-m', 'venv', (Join-Path $projectRoot '.venv')) -Activity 'Creating the local Python environment (first run)'
        if ($venvExit -ne 0) { throw 'Could not create .venv. Install Python 3.11 or newer first.' }
    } else { throw 'Create the environment first with .\run.ps1 setup' }
}
$env:PYTHONPATH = Join-Path $projectRoot 'src'
$env:PYTHONUTF8 = '1'
Push-Location -LiteralPath $projectRoot
try {
    if ($Task -in @('app','setup')) {
        $dependencyExit = Invoke-WildTrackProcess -Executable $projectPython -ProcessArgs @('-X', 'utf8', (Join-Path $projectRoot 'tools\check_requirements.py'), 'requirements.txt') -Activity 'Checking installed dependencies locally'
        if ($dependencyExit -ne 0) {
            Write-Host '[WildTrack] Installing missing/incompatible dependencies; existing compatible packages are reused.'
            Write-Host '[WildTrack] The first installation (including PyTorch) can take several minutes. The web server starts after it finishes.'
            $installExit = Invoke-WildTrackProcess -Executable $projectPython -ProcessArgs @('-X', 'utf8', '-m', 'pip', '--disable-pip-version-check', 'install', '-r', 'requirements.txt') -Activity 'Installing missing or incompatible dependencies'
            if ($installExit -ne 0) { throw 'Dependency installation failed. Close running WildTrack servers (Windows may lock cv2), check your network and rerun .\run.ps1.' }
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
            Write-Host '[WildTrack] Checking/downloading models and demo media, then loading ConvNeXt and MegaDetector (YOLO).'
            Write-Host '[WildTrack] The web link appears below only when startup is complete.'
            $env:WILDTRACK_DEV_RELOAD = '1'
            $previousPreload = $env:WILDTRACK_PRELOAD_MODEL
            $env:WILDTRACK_PRELOAD_MODEL = '1'
            try {
                $appExit = Invoke-WildTrackProcess -Executable $projectPython -ProcessArgs (@('-X', 'utf8', '-m', 'uvicorn', 'wildtrack.api:app', '--host', '127.0.0.1', '--port', '8502', '--reload', '--reload-dir', 'src', '--timeout-graceful-shutdown', '3', '--no-use-colors') + $TaskArgs) -Activity 'Preparing models and starting the web server' -WebServer
            } finally { $env:WILDTRACK_PRELOAD_MODEL = $previousPreload }
        }
        'train' { & $projectPython -X utf8 (Join-Path $projectRoot 'kaggle_job\train_convnext_probe.py') @TaskArgs }
        'calibrate' { & $projectPython -X utf8 (Join-Path $projectRoot 'kaggle_job\calibrate_convnext_unknown.py') @TaskArgs }
        'test' { & $projectPython -X utf8 -m unittest discover -s tests -v }
    }
    $taskExitCode = if ($Task -eq 'setup') { 0 } elseif ($Task -eq 'app') { $appExit } else { $LASTEXITCODE }
} finally { Pop-Location }
exit $taskExitCode
