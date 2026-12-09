#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <dump-file>"
  exit 1
fi

DUMP_FILE="$1"
TARGET_DB="${2:-rfsi_restore_check}"

docker exec -i rfsi-db psql -U rfsi -d postgres -c "DROP DATABASE IF EXISTS $TARGET_DB;"
docker exec -i rfsi-db createdb -U rfsi "$TARGET_DB"
docker exec -i rfsi-db pg_restore -U rfsi -d "$TARGET_DB" --no-owner < "$DUMP_FILE"
echo "Restored $DUMP_FILE into $TARGET_DB"
