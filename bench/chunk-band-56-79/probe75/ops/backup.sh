#!/usr/bin/env bash
set -euo pipefail
pg_dump --format=custom "$DATABASE_URL" | gzip > "/backup/$(date +%F).dump.gz"
find /backup -name '*.dump.gz' -mtime +30 -delete
