# Manually reset downloaded/generated assets before testing first-run downloads.
# Keeps source, model metadata, sample manifest, .venv, .git and sibling backups.
$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath($PSScriptRoot)
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot 'configs\model_download.json')) -or
    -not (Test-Path -LiteralPath (Join-Path $projectRoot 'configs\sample_download.json'))) {
    throw 'Model/media download configs are missing. Refusing to reset assets.'
}

# This local reset deletes training history/data; verify the prepared backups.
$backupRoot = [System.IO.Path]::GetFullPath((Join-Path $projectRoot '..\submission'))
foreach ($backupName in @('24127318_dataset_backup.zip','24127318_p03_source.zip')) {
    $backupPath = Join-Path $backupRoot $backupName
    $expectedHash = ((Get-Content -LiteralPath ($backupPath + '.sha256') -Raw).Trim() -split '\s+')[0]
    if ((Get-FileHash -LiteralPath $backupPath -Algorithm SHA256).Hash -ne $expectedHash) {
        throw "Backup hash mismatch: $backupName"
    }
}

$activeServers = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'python.exe' -and $_.CommandLine -and
    $_.CommandLine.Contains((Join-Path $projectRoot '.venv\Scripts\python.exe')) -and
    $_.CommandLine.Contains('-m uvicorn wildtrack.api:app')
})
if ($activeServers.Count -gt 0) {
    throw 'Stop WildTrack with Ctrl+C before resetting downloaded assets.'
}

foreach ($relativeTarget in @('data','results','models\detection\extra_download_parts')) {
    $target = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $relativeTarget))
    if (-not $target.StartsWith($projectRoot + '\',[System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'Reset target is outside the project.'
    }
    if (Test-Path -LiteralPath $target) {
        if ((Get-Item -LiteralPath $target -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
            throw "Refusing a linked directory: $target"
        }
        Remove-Item -LiteralPath $target -Recurse -Force
        Write-Output "Removed: $relativeTarget"
    }
}

foreach ($relativeFile in @('models\wildtrack-vision.pt','models\detection\MDV6-yolov10-e-1280.pt')) {
    $target = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $relativeFile))
    if (-not $target.StartsWith($projectRoot + '\',[System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'Model target is outside the project.'
    }
    if (Test-Path -LiteralPath $target) {
        Remove-Item -LiteralPath $target -Force
        Write-Output "Removed: $relativeFile"
    }
}

$sampleRoot = [System.IO.Path]::GetFullPath((Join-Path $projectRoot 'web\samples'))
if (-not $sampleRoot.StartsWith($projectRoot + '\',[System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Sample target is outside the project.'
}
if ((Get-Item -LiteralPath $sampleRoot -Force).Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
    throw 'Refusing a linked samples directory.'
}
foreach ($mediaFile in @(Get-ChildItem -LiteralPath $sampleRoot -File | Where-Object { $_.Extension -in @('.jpg','.mp4') })) {
    if ($mediaFile.DirectoryName -ne $sampleRoot) { throw 'Unexpected sample path.' }
    Remove-Item -LiteralPath $mediaFile.FullName -Force
}
Write-Output 'Reset finished. Model metadata, sample manifest and backups were kept.'
Write-Output 'Run: powershell -ExecutionPolicy Bypass -File .\run.ps1'
