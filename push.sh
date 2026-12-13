#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# CONFIGURACIÓN Y ANCLAJE AL MÓDULO
# ============================================================
REMOTE="origin"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ============================================================
# FUNCIONES GENERALES Y GIT
# ============================================================
show_header() {
    echo ""
    echo "🚀 Preparando cambios de ML.Millonario para enviar al repositorio..."
    echo ""
}

get_current_branch() {
    CURRENT_BRANCH=$(git branch --show-current)
    if [[ -z "$CURRENT_BRANCH" ]]; then
        echo "❌ No se pudo determinar la rama actual."
        exit 1
    fi
    echo "🌿 Rama actual: $CURRENT_BRANCH"
}

fetch_remote() {
    echo "📶 Actualizando información remota..."
    if ! git fetch "$REMOTE" "$CURRENT_BRANCH" 2>/dev/null; then
        echo "⚠️ No se pudo actualizar el remoto (quizás aún no exista la rama en origin)."
        REMOTE_BRANCH=""
    else
        REMOTE_BRANCH="$REMOTE/$CURRENT_BRANCH"
    fi
}

get_history_state() {
    if [[ -z "$REMOTE_BRANCH" ]]; then
        LOCAL_COMMITS=$(git rev-list --count HEAD)
        REMOTE_COMMITS=0
    else
        read -r LOCAL_COMMITS REMOTE_COMMITS <<< \
            "$(git rev-list --left-right --count HEAD..."$REMOTE_BRANCH")"
    fi
}

show_history_state() {
    echo ""
    echo "🔎 Estado del historial:"
    echo "Local:  $LOCAL_COMMITS commits"
    echo "Remote: $REMOTE_COMMITS commits"
    echo ""
}

resolve_divergence() {
    echo ""
    echo "⚠️ HISTORIAL DIVERGENTE"
    echo "Local:  $LOCAL_COMMITS commits | Remote: $REMOTE_COMMITS commits"
    echo ""
    echo "1. 🚧 Rebase (Recomendado para mantener historial limpio)"
    echo "2. 🔀 Merge"
    echo "3. 🚪 Salir"
    read -r -p "Selecciona una opción: " res_option

    case "$res_option" in
        1)
            echo ""
            echo "🚧 Ejecutando Rebase..."
            if git rebase "$REMOTE_BRANCH"; then
                echo "✅ Rebase completado."
                return 0
            else
                echo ""
                echo "🚨 REBASE DETENIDO por conflictos. Resuélvelos manualmente y usa 'git rebase --continue'."
                exit 1
            fi
            ;;
        2)
            echo ""
            echo "🔀 Ejecutando Merge..."
            if git merge "$REMOTE_BRANCH"; then
                echo "✅ Merge completado."
                return 0
            else
                echo ""
                echo "🚨 MERGE DETENIDO por conflictos. Resuélvelos manualmente y haz commit."
                exit 1
            fi
            ;;
        *)
            echo "🛑 Operación cancelada."
            exit 0
            ;;
    esac
}

analyze_history() {
    fetch_remote
    get_history_state
    show_history_state

    if [[ "$LOCAL_COMMITS" -gt 0 && "$REMOTE_COMMITS" -gt 0 ]]; then
        resolve_divergence
        fetch_remote
        get_history_state
    elif [[ "$LOCAL_COMMITS" -eq 0 && "$REMOTE_COMMITS" -gt 0 ]]; then
        echo "⬇️ El remoto contiene commits nuevos. Ejecuta ./pull.sh primero."
        exit 1
    fi
}

show_working_tree() {
    echo ""
    echo "📋 Estado del working tree en ML.Millonario:"
    if [[ -z "$(git status --porcelain -- "$PROJECT_DIR")" ]]; then
        echo "   limpio."
        return 1
    fi
    git status --short -- "$PROJECT_DIR"
    return 0
}

# ============================================================
# ENTORNO DE ESTUDIO Y UV (PYTHON)
# ============================================================
verify_uv() {
    if ! command -v uv >/dev/null 2>&1; then
        echo "❌ 'uv' no está instalado. Instálalo con: curl -LsSf https://astral.sh/uv/install.sh | sh"
        exit 1
    fi
}

sync_uv_and_export() {
    echo ""
    echo "🐍 Verificando entorno virtual con UV..."
    if [[ ! -d "$PROJECT_DIR/.venv" ]]; then
        echo "📦 Creando .venv con Python 3.12..."
        uv venv "$PROJECT_DIR/.venv" --python 3.12 >/dev/null
        echo "✅ .venv creado."
    fi

    if [[ -f "$PROJECT_DIR/pyproject.toml" ]]; then
        uv sync --project "$PROJECT_DIR" >/dev/null
        uv export --project "$PROJECT_DIR" --no-hashes --format requirements-txt -o "$PROJECT_DIR/requirements.txt" >/dev/null
        echo "✅ Dependencias sincronizadas y requirements.txt exportado."
    elif [[ -f "$PROJECT_DIR/requirements.txt" ]]; then
        uv pip install --python "$PROJECT_DIR/.venv/bin/python" -r "$PROJECT_DIR/requirements.txt" >/dev/null
        echo "✅ Dependencias instaladas desde requirements.txt."
    fi

    PYTHON_VERSION=$(uv run --project "$PROJECT_DIR" python --version)
    echo "✅ Runtime: $PYTHON_VERSION"
}

run_lint_and_tests() {
    echo ""
    echo "🔎 Validando código en ML.Millonario (Flake8)..."
    if uv run --project "$PROJECT_DIR" --with flake8 flake8 \
        --max-line-length=100 \
        --extend-ignore=E203 \
        --exclude=".venv,__pycache__,*.ipynb" \
        "$PROJECT_DIR" >/dev/null 2>&1; then
        echo "✅ Flake8: 0 errores críticos."
    else
        echo "⚠️ Flake8 encontró advertencias de formato (el push continuará)."
    fi

    echo ""
    echo "🧪 Ejecutando tests (Pytest)..."
    if [[ -d "$PROJECT_DIR/tests" ]]; then
        if ! uv run --project "$PROJECT_DIR" --with pytest pytest "$PROJECT_DIR/tests" -v; then
            echo "❌ Los tests fallaron. Push bloqueado."
            exit 1
        fi
        echo "✅ Tests pasaron correctamente."
    else
        echo "⏩ Carpeta 'tests/' no encontrada. Saltando pruebas."
    fi
}

# ============================================================
# COMMIT Y PUSH
# ============================================================
create_commit() {
    echo ""
    echo "🟢 Preparando commit para ML.Millonario..."
    echo "1) feat (✨ Nueva característica) | 2) fix (🐛 Bugfix) | 3) chore (⚙️ Config) | 4) refactor (♻️) | 5) docs (📚) | 6) study (🎓 Laboratorio/Apuntes)"
    read -r -p "Elige una opción (1-6): " option

    case "$option" in
        1) type="feat" ;;
        2) type="fix" ;;
        3) type="chore" ;;
        4) type="refactor" ;;
        5) type="docs" ;;
        6) type="study" ;;
        *) type="chore" ;;
    esac

    read -r -p "✍️ Mensaje del commit: " commit_msg
    if [[ -z "$commit_msg" ]]; then
        echo "❌ El mensaje no puede estar vacío."
        exit 1
    fi

    git add "$PROJECT_DIR"
    git commit -m "$type: $commit_msg"
}

push_changes() {
    echo ""
    echo "🌐 Subiendo a GitHub ($CURRENT_BRANCH)..."
    if git push "$REMOTE" "$CURRENT_BRANCH"; then
        echo "✨ ¡Push exitoso!"
    else
        echo "❌ Error en el push. Verifica tu conexión o permisos."
        exit 1
    fi
}

# ============================================================
# MAIN
# ============================================================
main() {
    cd "$PROJECT_DIR"
    show_header
    verify_uv
    get_current_branch
    analyze_history

    if ! show_working_tree; then
        if [[ "$LOCAL_COMMITS" -gt 0 ]]; then
            push_changes
        else
            echo "✅ Nada que enviar en ML.Millonario."
        fi
        exit 0
    fi

    sync_uv_and_export
    run_lint_and_tests
    create_commit

    fetch_remote
    get_history_state
    if [[ "$REMOTE_COMMITS" -gt 0 ]]; then
        echo "⛔ El remoto cambió mientras validabas. Resolviendo..."
        resolve_divergence
    fi

    push_changes
}

main "$@"