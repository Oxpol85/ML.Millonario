#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/ml-millonario"
cd "$APP_DIR"

# Soporta tanto argumento directo (./mlm.sh rapido) como llave SSH restringida ($SSH_ORIGINAL_COMMAND)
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
    df -h /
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
    mkdir -p "$APP_DIR/backups"
    /home/ubuntu/.local/bin/uv run --no-sync python - <<'PY'
import sqlite3
from datetime import datetime
from pathlib import Path

src = Path("/opt/ml-millonario/data/ml_millonario.db")
dst = Path("/opt/ml-millonario/backups") / f"ml_millonario_{datetime.now():%Y%m%d_%H%M%S}.db"
with sqlite3.connect(src) as c_src, sqlite3.connect(dst) as c_dst:
    c_src.backup(c_dst)
print(f"OK backup consistente: {dst} ({dst.stat().st_size} bytes)")
PY
    ls -lht "$APP_DIR/backups" | head -n 6
    ;;
  logs)
    journalctl -t mlm-job -n 60 --no-pager || true
    ;;
  *)
    echo "Acciones permitidas: estado | rapido | full | full-push | backup | logs"
    exit 2
    ;;
esac
