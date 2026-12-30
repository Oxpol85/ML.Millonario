#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export JOBLIB_MULTIPROCESSING=0

exec 9>/tmp/ml_millonario.lock
flock -n 9 || { echo "Ya hay una corrida activa de ML.Millonario."; exit 0; }

DO_PUSH=0
SKIP_ML=0
for arg in "$@"; do
  case "$arg" in
    --push) DO_PUSH=1 ;;
    --skip-ml) SKIP_ML=1 ;;
    *) echo "Uso: $0 [--push] [--skip-ml]"; exit 2 ;;
  esac
done

echo "======================================================================"
echo "ML.MILLONARIO (OCI / SQLite) - $(date '+%Y-%m-%d %H:%M:%S')"
echo "======================================================================"

if [ "$SKIP_ML" -eq 0 ]; then
  echo "[1/4] Descargando sorteos oficiales..."
  uv run --no-sync python descarga_historial_baloto.py

  echo "[2/4] Ejecutando ensamble Walk-Forward, MLP y auditoría..."
  uv run --no-sync python analizar_ml.py
  uv run --no-sync python red_neuronal_mlp.py
  uv run --no-sync python comparar_rf_vs_mlp.py
  uv run --no-sync python auditoria_profunda.py
  uv run --no-sync python motor_estandar_loteria.py
else
  echo "[1-2/4] Omitido (--skip-ml)."
fi

echo "[3/4] Actualizando SQLite, reportes web, archivo y CSV BI..."
uv run --no-sync python portfolio_ds.py
uv run --no-sync python archivar_historico.py --modo live --zip
uv run --no-sync python generar_resultados_html.py
uv run --no-sync python bi_exports/append_sorteo_bi.py

echo "[4/4] Publicación Git..."
if [ "$DO_PUSH" -eq 1 ]; then
  git add docs/ data/historico_baloto.csv reports/bitacora_seguimiento.csv reports/diagnostico_ml.json
  if git diff --cached --quiet; then
    echo "Sin cambios nuevos en docs/ o historico_baloto.csv."
  else
    git commit -m "chore(pipeline): actualizar pronostico y BI OCI ($(date '+%Y-%m-%d %H:%M'))"
    git push origin main
  fi
else
  echo "Modo seguro (sin --push). Revisa con: git status -sb && git diff --stat"
fi
