#!/usr/bin/env zsh
set -euo pipefail

# Ir siempre a la raíz del repositorio ML.Millonario
cd "$(dirname "$0")"

echo "======================================================================"
echo "🚀 INICIANDO PIPELINE COMPLETO — ML.MILLONARIO ($(date '+%Y-%m-%d %H:%M:%S'))"
echo "======================================================================"

echo "\n[1/4] 📥 Descargando y sincronizando últimos sorteos oficiales..."
uv run python descarga_historial_baloto.py

echo "\n[2/4] 🧠 Ejecutando ensamble Machine Learning y validación Walk-Forward..."
uv run python analizar_ml.py

echo "\n[3/4] 📊 Generando Dashboard Web, Reporte TXT y Boletín Editorial PDF..."
uv run python portfolio_ds.py

echo "\n[4/4] 🌐 Publicando actualización en GitHub Pages..."
git add descarga_historial_baloto.py analizar_ml.py portfolio_ds.py reporte_ejecutivo.py run.sh pyproject.toml uv.lock docs/

if git diff --cached --quiet; then
  echo "ℹ️  Sin cambios nuevos que subir a GitHub."
else
  FECHA_COMMIT=$(date '+%Y-%m-%d %H:%M')
  git commit -m "chore(pipeline): actualizacion automatica sorteos, ML y boletin PDF (${FECHA_COMMIT})"
  git push origin main
  echo "✅ Despliegue completado en https://oxpol85.github.io/ML.Millonario/"
fi

echo "\n📄 Abriendo Boletín Ejecutivo PDF actualizado..."
open docs/informe_ejecutivo_ml.pdf
