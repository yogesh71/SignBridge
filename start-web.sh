#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
project="$PWD"
case "${1:-}" in
  "") build=true ;;
  --serve-only) build=false ;;
  *) echo "Usage: ./start-web.sh [--serve-only]" >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then
  echo "Usage: ./start-web.sh [--serve-only]" >&2
  exit 2
fi
tls=()
if [[ -n "${SIGNBRIDGE_TLS_CERT:-}${SIGNBRIDGE_TLS_KEY:-}" ]]; then
  if [[ ! -r "${SIGNBRIDGE_TLS_CERT:-}" || ! -r "${SIGNBRIDGE_TLS_KEY:-}" ]]; then
    echo "Set SIGNBRIDGE_TLS_CERT and SIGNBRIDGE_TLS_KEY to readable PEM files." >&2
    exit 1
  fi
  tls=(--ssl-certfile "$SIGNBRIDGE_TLS_CERT" --ssl-keyfile "$SIGNBRIDGE_TLS_KEY")
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "Create the project's .venv using the README setup commands." >&2
  exit 1
fi
node_bin="${SIGNBRIDGE_NODE:-node}"
if [[ -z "${SIGNBRIDGE_NODE:-}" && -x web/.local-node ]]; then
  node_bin="$project/web/.local-node"
fi
if [[ "$build" == true ]]; then
  if [[ ! -f web/node_modules/vite/bin/vite.js ]]; then
    echo "Install frontend dependencies with pnpm --dir web install --frozen-lockfile." >&2
    exit 1
  fi
  (
    cd web
    "$node_bin" node_modules/typescript/bin/tsc --noEmit
    "$node_bin" node_modules/vite/bin/vite.js build
  )
fi
if [[ ! -f web/dist/index.html ]]; then
  echo "Build the production frontend with ./start-web.sh first." >&2
  exit 1
fi
exec .venv/bin/python -m uvicorn web_app:app --host 127.0.0.1 --port "${PORT:-8000}" \
  --ws-max-size 6553620 --ws-max-queue 2 --no-proxy-headers ${tls[@]+"${tls[@]}"}
