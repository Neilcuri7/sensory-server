#!/usr/bin/env bash
# ==============================================================================
# Sensory Server (Puerto 8888)
# Unifica STT, TTS, Visión y OCR en 1 solo proceso
# Soporta niveles de ejecución: --tier [light|full]
# Opcional: --with-rvc
# ==============================================================================
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

if [ -z "${IN_NIX_SHELL:-}" ] && [ -f "$DIR/shell.nix" ] && command -v nix-shell >/dev/null 2>&1; then
  quoted_args=""
  if [ $# -gt 0 ]; then
    printf -v quoted_args '%q ' "$@"
  fi
  exec nix-shell "$DIR/shell.nix" --run "exec '$DIR/run_sensory_server.sh' ${quoted_args}"
fi

TIER="${SENSORY_TIER:-full}"
WITH_RVC=false
REMAINING_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier)
      TIER="${2:-full}"
      shift 2
      ;;
    --tier=*)
      TIER="${1#*=}"
      shift 1
      ;;
    --with-rvc)
      WITH_RVC=true
      shift 1
      ;;
    *)
      REMAINING_ARGS+=("$1")
      shift 1
      ;;
  esac
done

export SENSORY_TIER="$(echo "$TIER" | tr '[:upper:]' '[:lower:]')"
if [ "$WITH_RVC" = true ]; then
  export SENSORY_WITH_RVC=1
fi

if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

export SENSORY_PORT=${SENSORY_PORT:-${AOI_SENSORY_PORT:-8888}}
export SENSORY_HOST=${SENSORY_HOST:-${AOI_SENSORY_HOST:-0.0.0.0}}
export SENSORY_CPU_THREADS=${SENSORY_CPU_THREADS:-4}

echo "Iniciando Sensory Server en $SENSORY_HOST:$SENSORY_PORT (Tier: $SENSORY_TIER, RVC: ${SENSORY_WITH_RVC:-0}, CPU Threads: $SENSORY_CPU_THREADS)..."
exec python app.py "${REMAINING_ARGS[@]}"
