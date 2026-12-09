$ErrorActionPreference = "Stop"

# Load .env from repo root
if (Test-Path ".env") {
    Get-Content ".env" | ForEach-Object {
        if ($_ -match '^\s*([^#][^=]+)=(.*)$') {
            [Environment]::SetEnvironmentVariable($Matches[1].Trim(), $Matches[2].Trim(), "Process")
        }
    }
}

$backupDir = $env:BACKUP_DIR
$dataDir = $env:DATA_DIR
if (-not $backupDir) { $backupDir = "C:\rfsi-backups" }
if (-not $dataDir) { $dataDir = "C:\rfsi-data" }

New-Item -ItemType Directory -Force -Path $backupDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"

$dumpPath = Join-Path $backupDir "rfsi-db-$stamp.dump"
$filesPath = Join-Path $backupDir "rfsi-files-$stamp.zip"

# Database backup via Docker container
docker exec rfsi-db pg_dump -U rfsi -Fc rfsi > $dumpPath
if ($LASTEXITCODE -ne 0) { throw "pg_dump failed" }

# Signal files backup
$uploadsDir = Join-Path $dataDir "uploads"
if (Test-Path $uploadsDir) {
    Compress-Archive -Path $uploadsDir -DestinationPath $filesPath -Force
}

# Retain 30 most recent backups of each kind
Get-ChildItem $backupDir -Filter "rfsi-db-*.dump" | Sort-Object LastWriteTime -Descending | Select-Object -Skip 30 | Remove-Item -Force
Get-ChildItem $backupDir -Filter "rfsi-files-*.zip" | Sort-Object LastWriteTime -Descending | Select-Object -Skip 30 | Remove-Item -Force

Write-Host "Backup complete: $stamp -> $backupDir"
