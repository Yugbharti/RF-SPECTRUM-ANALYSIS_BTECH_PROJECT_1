#!/usr/bin/env bash
set -euo pipefail

if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p "$BACKUP_DIR"

# Database (custom format, compressed)
docker exec rfsi-db pg_dump -U rfsi -Fc rfsi > "$BACKUP_DIR/rfsi-db-$STAMP.dump"

# Uploaded signal files
if [ -d "$DATA_DIR/uploads" ]; then
  tar -czf "$BACKUP_DIR/rfsi-files-$STAMP.tar.gz" -C "$DATA_DIR" uploads
fi

# Keep the 30 most recent backups of each kind
ls -1t "$BACKUP_DIR"/rfsi-db-*.dump 2>/dev/null | tail -n +31 | xargs -r rm --
ls -1t "$BACKUP_DIR"/rfsi-files-*.tar.gz 2>/dev/null | tail -n +31 | xargs -r rm --

echo "Backup complete: $STAMP"
