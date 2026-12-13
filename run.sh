#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# CONFIGURACIÓN Y ANCLAJE AL MÓDULO
# ============================================================
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTO_PUSH="${1:-}"

cd "$PROJECT_DIR"

echo ""
echo "============================================================"
echo "🎯 PIPELINE COMPLETO: ACTUALIZACIÓN + ML + GIT PUSH"
echo "============================================================"

# 1. Verificar uv y sincronizar entorno
if ! command -v uv >/dev/null 2>&1; then
    echo "❌ 'uv' no está instalado. Instálalo con: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

echo ""
echo "🐍 [1/3] Sincronizando entorno virtual con uv..."
uv sync --project "$PROJECT_DIR" >/dev/null

# 2. Actualizar histórico incremental (2017 -> hoy)
echo ""
echo "📥 [2/3] Actualizando histórico de Baloto y Revancha..."
uv run --project "$PROJECT_DIR" python "$PROJECT_DIR/descarga_historial_baloto.py"

# 3. Ejecutar modelo de Machine Learning para el próximo sorteo
echo ""
echo "🤖 [3/3] Ejecutando modelo ML para el próximo sorteo..."
uv run --project "$PROJECT_DIR" python "$PROJECT_DIR/analizar_ml.py"

# 4. Verificar cambios y subir a GitHub
echo ""
echo "------------------------------------------------------------"
if [[ -z "$(git status --porcelain -- "$PROJECT_DIR")" ]]; then
    echo "ℹ️  No hubo sorteos nuevos ni cambios pendientes por subir."
    exit 0
fi

if [[ "$AUTO_PUSH" == "--auto" ]]; then
    FECHA_HOY="$(date +%Y-%m-%d)"
    echo "⚡ Modo automático (--auto): exportando dependencias y subiendo..."
    uv export --project "$PROJECT_DIR" --no-hashes --format requirements-txt \
        -o "$PROJECT_DIR/requirements.txt" >/dev/null
    git add "$PROJECT_DIR"
    git commit -m "chore(data): actualizar historico Baloto ($FECHA_HOY)"
    git push origin "$(git branch --show-current)"
    echo "✨ ¡Actualización y push automático completados!"
else
    if [[ -x "$PROJECT_DIR/push.sh" ]]; then
        exec "$PROJECT_DIR/push.sh"
    else
        echo "❌ No se encontró push.sh con permisos de ejecución en $PROJECT_DIR."
        exit 1
    fi
fi
