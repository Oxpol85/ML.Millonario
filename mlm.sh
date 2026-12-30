#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/ml-millonario"
cd "$APP_DIR"

# Soporta argumento directo (./mlm.sh rapido) o llave SSH restringida ($SSH_ORIGINAL_COMMAND)
ACCION="${1:-${SSH_ORIGINAL_COMMAND:-estado}}"
ACCION="$(printf '%s' "$ACCION" | awk '{print $1}')"

run_caged() {
  sudo systemd-run --pipe --wait --collect \
    --uid=ubuntu --gid=ubuntu \
    -p SyslogIdentifier=mlm-job \
    -p WorkingDirectory="$APP_DIR" \
    -p Environment="HOME=/home/ubuntu" \
    -p MemoryAccounting=yes \
    -p MemoryMax=450M \
    -p MemorySwapMax=1400M \
    -p CPUQuota=60% \
    -p Nice=19 \
    -p OOMScoreAdjust=500 \
    "$@"
}

case "$ACCION" in
  estado)
    echo "=== Recursos VM ==="
    free -h
    df -h / /mnt/roundking 2>/dev/null || df -h /
    echo "=== Servicios 24/7 ==="
    echo "english-club-api: $(systemctl is-active english-club-api.service || true)"
    echo "nginx:            $(systemctl is-active nginx.service || true)"
    echo "=== SQLite y Repo ==="
    /home/ubuntu/.local/bin/uv run --no-sync python -c "import sqlite3; c=sqlite3.connect('data/ml_millonario.db'); print('seguimiento_sorteos:', c.execute('SELECT COUNT(*) FROM seguimiento_sorteos').fetchone()[0], '| archivo_informes:', c.execute('SELECT COUNT(*) FROM archivo_informes').fetchone()[0])"
    tail -n 1 data/historico_baloto.csv
    git status -sb
    ;;
  rapido)
    run_caged "$APP_DIR/run_oci.sh" --skip-ml
    ;;
  full)
    run_caged "$APP_DIR/run_oci.sh"
    ;;
  full-push)
    run_caged "$APP_DIR/run_oci.sh" --push
    ;;
  backup)
    if [ -d /mnt/roundking/backups/ml-millonario ] && [ -w /mnt/roundking/backups/ml-millonario ]; then
      BACKUP_DIR="/mnt/roundking/backups/ml-millonario"
    else
      BACKUP_DIR="$APP_DIR/backups"
      mkdir -p "$BACKUP_DIR"
    fi
    BACKUP_DIR="$BACKUP_DIR" /home/ubuntu/.local/bin/uv run --no-sync python - <<'PY_EOF'
import os
import sqlite3
from datetime import datetime
from pathlib import Path

src = Path("/opt/ml-millonario/data/ml_millonario.db")
dst = Path(os.environ["BACKUP_DIR"]) / f"ml_millonario_{datetime.now():%Y%m%d_%H%M%S}.db"
with sqlite3.connect(src) as c_src, sqlite3.connect(dst) as c_dst:
    c_src.backup(c_dst)
print(f"OK backup consistente: {dst} ({dst.stat().st_size} bytes)")
PY_EOF
    find "$BACKUP_DIR" -maxdepth 1 -name 'ml_millonario_*.db' -mtime +14 -delete
    ls -lht "$BACKUP_DIR"/ml_millonario_*.db 2>/dev/null | head -n 6
    ;;
  logs)
    journalctl -t mlm-job -n 60 --no-pager || true
    echo "=== cron.log (últimas 25 líneas) ==="
    tail -n 25 "$APP_DIR/logs/cron.log" 2>/dev/null || echo "(sin corridas cron aún)"
    ;;
  *)
    echo "Acciones permitidas: estado | rapido | full | full-push | backup | logs"
    exit 2
    ;;
esac
