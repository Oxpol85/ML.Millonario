#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# CONFIGURACIÓN Y ANCLAJE AL MÓDULO
# ============================================================
REMOTE="origin"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ============================================================
# UTILIDADES
# ============================================================
error() {
    echo "❌ $1"
    exit 1
}

separator() {
    echo ""
    echo "------------------------------------------------------------"
    echo ""
}

# ============================================================
# 1. VERIFICAR REPOSITORIO Y WORKING TREE
# ============================================================
check_repository() {
    if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        error "Este directorio no es un repositorio Git."
    fi
}

check_working_tree() {
    if [[ -n "$(git status --porcelain)" ]]; then
        echo "❌ Hay cambios locales pendientes en el repositorio (Working tree sucio)."
        echo ""
        git status --short
        echo ""
        echo "🛑 Sincronización cancelada para proteger tus cambios no guardados."
        echo "🌐 Ejecuta ./push.sh para commitear primero, o usa 'git stash' para guardarlos temporalmente."
        exit 1
    fi
}

get_current_branch() {
    CURRENT_BRANCH=$(git branch --show-current)
    if [[ -z "$CURRENT_BRANCH" ]]; then
        error "No se pudo determinar la rama actual."
    fi
    echo "🌿 Rama actual: $CURRENT_BRANCH"
}

# ============================================================
# 2. ACTUALIZAR Y ANALIZAR HISTORIAL
# ============================================================
fetch_remote() {
    echo ""
    echo "📶 Actualizando información remota..."
    if ! git fetch "$REMOTE" "$CURRENT_BRANCH" 2>/dev/null; then
        echo "⚠️ No se encontró la rama remota o no hay conexión."
        REMOTE_EXISTS=false
        LOCAL_COMMITS=$(git rev-list --count HEAD)
        REMOTE_COMMITS=0
        HISTORY_STATE="LOCAL_AHEAD"
        return
    fi
    REMOTE_EXISTS=true
}

analyze_history() {
    if [[ "$REMOTE_EXISTS" == false ]]; then
        return
    fi

    LOCAL_COMMITS=$(git rev-list --count "$REMOTE/$CURRENT_BRANCH..HEAD")
    REMOTE_COMMITS=$(git rev-list --count "HEAD..$REMOTE/$CURRENT_BRANCH")

    echo ""
    echo "🔎 Estado del historial:"
    echo "Local:  $LOCAL_COMMITS commits pendientes de subir."
    echo "Remote: $REMOTE_COMMITS commits nuevos en la nube."
    echo ""

    if [[ "$LOCAL_COMMITS" -eq 0 && "$REMOTE_COMMITS" -eq 0 ]]; then
        HISTORY_STATE="SYNC"
    elif [[ "$LOCAL_COMMITS" -gt 0 && "$REMOTE_COMMITS" -eq 0 ]]; then
        HISTORY_STATE="LOCAL_AHEAD"
    elif [[ "$LOCAL_COMMITS" -eq 0 && "$REMOTE_COMMITS" -gt 0 ]]; then
        HISTORY_STATE="REMOTE_AHEAD"
    else
        HISTORY_STATE="DIVERGED"
    fi
}

# ============================================================
# 3. MANEJADORES DE ESTADO GIT
# ============================================================
handle_sync() {
    echo "🟢 El repositorio Git ya está 100% sincronizado."
}

handle_local_ahead() {
    echo "🆙 Tienes commits locales que todavía no están en GitHub."
    echo "💡 Ejecuta ./push.sh para publicar tus cambios cuando estés listo."
}

handle_remote_ahead() {
    echo "📥 GitHub contiene cambios nuevos."
    echo "⬇️ Actualizando mediante Fast-Forward..."

    if ! git pull --ff-only "$REMOTE" "$CURRENT_BRANCH"; then
        echo ""
        echo "❌ Git no pudo realizar Fast-Forward. Es posible que la historia haya cambiado."
        echo "⚠️ Se requiere intervención manual (git pull --rebase)."
        exit 1
    fi
    echo "✅ Código descargado y actualizado correctamente."
}

show_divergence_diagnosis() {
    separator
    echo "⚠️ HISTORIAL DIVERGENTE"
    echo "Local:  $LOCAL_COMMITS commits | Remote: $REMOTE_COMMITS commits"
    echo ""
    echo "📌 Diferencias entre local y remoto:"
    git diff --stat "HEAD..$REMOTE/$CURRENT_BRANCH"
    echo ""
    echo "📌 Historial reciente:"
    git log --oneline --graph --decorate --all -15
    echo ""
}

divergence_menu() {
    while true; do
        echo ""
        echo "⚠️ HISTORIAL DIVERGENTE DETECTADO"
        echo "Tus cambios locales y la nube han tomado caminos distintos."
        echo ""
        echo "1) 🔎 Mostrar diagnóstico"
        echo "2) 🚧 Rebase (Recomendado: aplica tus cambios sobre lo que viene de la nube)"
        echo "3) 🔀 Merge  (Crea un commit de unión explícito)"
        echo "4) 🌐 Ejecutar Push.sh (Ir a enviar cambios)"
        echo "5) 🚪 Salir"
        echo ""

        read -r -p "Selecciona una opción: " option

        case "$option" in
            1) show_divergence_diagnosis ;;
            2)
                echo ""
                echo "🚧 Ejecutando Rebase..."
                if git rebase "$REMOTE/$CURRENT_BRANCH"; then
                    echo "✅ Rebase completado. Entorno alineado."
                    return 0
                else
                    echo ""
                    echo "🚨 REBASE DETENIDO. Hay conflictos en el código."
                    echo "Resuélvelos manualmente, ejecuta 'git add' y luego 'git rebase --continue'."
                    exit 1
                fi
                ;;
            3)
                echo ""
                echo "🔀 Ejecutando Merge..."
                if git merge "$REMOTE/$CURRENT_BRANCH"; then
                    echo "✅ Merge completado."
                    return 0
                else
                    echo ""
                    echo "🚨 MERGE DETENIDO por conflictos."
                    echo "Resuélvelos en tu editor, haz un commit y vuelve a ejecutar el script."
                    exit 1
                fi
                ;;
            4) echo "Cambiando a Push..."; exec "$PROJECT_DIR/push.sh" ;;
            5) echo "🛑 Operación cancelada."; exit 0 ;;
            *) echo "❌ Opción inválida." ;;
        esac
    done
}

# ============================================================
# 4. ECOSISTEMA PYTHON Y UV (ML.Millonario)
# ============================================================
sync_uv_environment() {
    echo ""
    echo "🐍 Verificando entorno virtual con UV en ML.Millonario..."

    if ! command -v uv >/dev/null 2>&1; then
        error "'uv' no está instalado. Ejecuta: curl -LsSf https://astral.sh/uv/install.sh | sh"
    fi

    if [[ ! -d "$PROJECT_DIR/.venv" ]]; then
        echo "📦 Creando .venv con Python 3.12..."
        uv venv "$PROJECT_DIR/.venv" --python 3.12 >/dev/null
        echo "✅ .venv creado."
    fi

    if [[ -f "$PROJECT_DIR/pyproject.toml" ]]; then
        echo "♻️ Sincronizando dependencias desde pyproject.toml / uv.lock..."
        uv sync --project "$PROJECT_DIR" >/dev/null
    elif [[ -f "$PROJECT_DIR/requirements.txt" ]]; then
        echo "♻️ Instalando dependencias desde requirements.txt..."
        uv pip install --python "$PROJECT_DIR/.venv/bin/python" -r "$PROJECT_DIR/requirements.txt" >/dev/null
    fi

    PYTHON_VERSION=$(uv run --project "$PROJECT_DIR" python --version)
    echo "✅ Runtime listo: $PYTHON_VERSION"
}

run_lint_and_tests() {
    echo ""
    echo "🔎 Validando código en ML.Millonario (Flake8)..."
    if uv run --project "$PROJECT_DIR" --with flake8 flake8 \
        --max-line-length=100 \
        --extend-ignore=E203 \
        --exclude=".venv,__pycache__,*.ipynb" \
        "$PROJECT_DIR" >/dev/null 2>&1; then
        echo "✅ Flake8: 0 errores de sintaxis o estilo."
    else
        echo "⚠️ Flake8 encontró advertencias de formato (no bloqueante en pull)."
    fi

    echo ""
    echo "🧪 Ejecutando tests..."
    if [[ -d "$PROJECT_DIR/tests" ]]; then
        if ! uv run --project "$PROJECT_DIR" --with pytest pytest "$PROJECT_DIR/tests" -v; then
            echo "❌ Cuidado: los tests locales fallaron tras la actualización."
        else
            echo "✅ Tests: todos pasaron."
        fi
    else
        echo "⏩ Carpeta 'tests/' no encontrada en ML.Millonario. Pruebas omitidas."
    fi
}

# ============================================================
# FLUJO PRINCIPAL
# ============================================================
main() {
    cd "$PROJECT_DIR"
    echo "♻️ Sincronizando entorno local con GitHub..."

    check_repository
    check_working_tree
    get_current_branch
    fetch_remote
    analyze_history

    case "$HISTORY_STATE" in
        SYNC) handle_sync ;;
        LOCAL_AHEAD) handle_local_ahead ;;
        REMOTE_AHEAD) handle_remote_ahead ;;
        DIVERGED) divergence_menu ;;
        *) error "Estado de historial desconocido." ;;
    esac

    sync_uv_environment
    run_lint_and_tests

    separator
    echo "🎉 Sincronización de entorno completada."
    echo "📁 Módulo: $(basename "$PROJECT_DIR")"
    echo "🌿 Rama:   $CURRENT_BRANCH"
    echo "📌 Commit: $(git rev-parse --short HEAD)"
    echo "🐍 Python: $(uv run --project "$PROJECT_DIR" python --version)"
    echo ""
}

main "$@"