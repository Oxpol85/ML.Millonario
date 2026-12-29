#!/usr/bin/env zsh
set -euo pipefail
cd "$(dirname "$0")"
echo "======================================================================"
echo "🚀 PIPELINE EVOLUTIVO — ML.MILLONARIO ($(date "+%Y-%m-%d %H:%M:%S"))"
echo "======================================================================"
echo "\n[1/5] 📥 Descargando y sincronizando últimos sorteos oficiales..."
uv run python descarga_historial_baloto.py
echo "\n[2/5] 📊 Ejecutando ensamble estadístico y validación Walk-Forward..."
uv run python analizar_ml.py
echo "\n[3/5] 🧠 Entrenando Red Neuronal MLP (32,16) y auditoría fuera de muestra..."
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run python red_neuronal_mlp.py
uv run python comparar_rf_vs_mlp.py
uv run python auditoria_profunda.py
uv run python motor_estandar_loteria.py
echo "\n[4/5] 📄 Generando Dashboard Web, Reporte TXT e Informe Ejecutivo Excel (100%/100%)..."
if ! nc -z 127.0.0.1 3306 >/dev/null 2>&1; then
  echo "🔌 Iniciando servidor local MySQL..."
  brew services start mysql >/dev/null 2>&1 || brew services start mysql@8.4 >/dev/null 2>&1 || sudo /usr/local/mysql/support-files/mysql.server start >/dev/null 2>&1
  sleep 3
fi
uv run python portfolio_ds.py
uv run python archivar_historico.py --modo live --zip
uv run python generar_resultados_html.py
uv run python bi_exports/append_sorteo_bi.py
echo "\n[5/5] 🌐 Publicando actualización en GitHub Pages..."
git add descarga_historial_baloto.py pagos_baloto.py analizar_ml.py red_neuronal_mlp.py comparar_rf_vs_mlp.py auditoria_profunda.py motor_estandar_loteria.py portfolio_ds.py reporte_ejecutivo.py archivar_historico.py generar_resultados_html.py run.sh pyproject.toml uv.lock docs/
if git diff --cached --quiet; then
  echo "ℹ️  Sin cambios nuevos que subir a GitHub."
else
  FECHA_COMMIT=$(date "+%Y-%m-%d %H:%M")
  git commit -m "chore(pipeline): actualizar pronostico y reporte (${FECHA_COMMIT})"
  git push origin main
  echo "✅ Despliegue completado en https://oxpol85.github.io/ML.Millonario/"
fi
echo "\n📊 Abriendo Dashboard Web e Informe Ejecutivo Excel (100%/100%)..."
open docs/index.html
