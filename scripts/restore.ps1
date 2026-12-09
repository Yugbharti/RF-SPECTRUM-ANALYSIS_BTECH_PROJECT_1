param(
    [Parameter(Mandatory = $true)]
    [string]$DumpFile,
    [string]$TargetDb = "rfsi_restore_check"
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path $DumpFile)) {
    throw "Dump file not found: $DumpFile"
}

docker exec rfsi-db psql -U rfsi -d postgres -c "DROP DATABASE IF EXISTS $TargetDb;"
if ($LASTEXITCODE -ne 0) { throw "Failed to drop $TargetDb" }

docker exec rfsi-db createdb -U rfsi $TargetDb
if ($LASTEXITCODE -ne 0) { throw "Failed to create $TargetDb" }

Get-Content -Path $DumpFile -Encoding Byte -ReadCount 0 | docker exec -i rfsi-db pg_restore -U rfsi -d $TargetDb --no-owner
if ($LASTEXITCODE -ne 0) { throw "pg_restore failed" }

Write-Host "Restored $DumpFile into database '$TargetDb'."
