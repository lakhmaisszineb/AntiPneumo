#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -d "$ROOT_DIR/.venv" ]]; then
  echo "Erreur: environnement Python .venv introuvable dans $ROOT_DIR" >&2
  exit 1
fi
for command_name in python3 curl npm; do
  command -v "$command_name" >/dev/null 2>&1 || { echo "Erreur: commande requise absente: $command_name" >&2; exit 1; }
done
if [[ ! -d "$ROOT_DIR/frontend/node_modules" ]]; then
  echo "Installation des dépendances frontend..."
  (cd "$ROOT_DIR/frontend" && npm ci) || { echo "Erreur: installation des dépendances frontend échouée." >&2; exit 1; }
fi

find_free_port() {
  local excluded="${1:-}"
  for port in $(seq 18473 18573); do
    [[ "$port" == "$excluded" ]] && continue
    if PORT="$port" python3 - <<'PY'
import os, socket
port=int(os.environ['PORT'])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(('127.0.0.1', port))
    except OSError:
        raise SystemExit(1)
PY
    then echo "$port"; return 0; fi
  done
  return 1
}

LOCK_FILE="/tmp/antipneumo-run.lock"
exec 9>"$LOCK_FILE"
if command -v flock >/dev/null 2>&1; then
  flock -n 9 || { echo "Erreur: une instance de run.sh est déjà active." >&2; exit 1; }
fi

BACKEND_PORT="$(find_free_port)" || { echo "Erreur: aucun port Backend disponible dans la plage 18473-18573." >&2; exit 1; }
FRONTEND_PORT="$(find_free_port "$BACKEND_PORT")" || { echo "Erreur: aucun port Frontend disponible dans la plage 18473-18573." >&2; exit 1; }

BACKEND_PID=""
FRONTEND_PID=""
cleanup() {
  trap - EXIT INT TERM
  [[ -n "$FRONTEND_PID" ]] && kill "$FRONTEND_PID" 2>/dev/null || true
  [[ -n "$BACKEND_PID" ]] && kill "$BACKEND_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  echo "AntiPneumo arrêté."
}
trap cleanup EXIT INT TERM

source "$ROOT_DIR/.venv/bin/activate"
command -v uvicorn >/dev/null 2>&1 || { echo "Erreur: uvicorn est absent de .venv (installez les dépendances backend)." >&2; exit 1; }
mkdir -p "$ROOT_DIR/logs"
(
  cd "$ROOT_DIR"
  exec uvicorn antipneumo.api.main:app --host 127.0.0.1 --port "$BACKEND_PORT"
) >"$ROOT_DIR/logs/backend.log" 2>&1 &
BACKEND_PID=$!

(
  cd "$ROOT_DIR/frontend"
  export VITE_API_BASE_URL="http://127.0.0.1:${BACKEND_PORT}"
  exec npm run dev -- --host 127.0.0.1 --port "$FRONTEND_PORT" --strictPort
) >"$ROOT_DIR/logs/frontend.log" 2>&1 &
FRONTEND_PID=$!

for attempt in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1 && curl -fsS "http://127.0.0.1:${FRONTEND_PORT}/" >/dev/null 2>&1; then
    echo "AntiPneumo démarré"
    echo "Frontend : http://127.0.0.1:${FRONTEND_PORT}"
    echo "Backend  : http://127.0.0.1:${BACKEND_PORT}"
    echo "Appuyez sur Ctrl+C pour arrêter les deux services."
    wait "$BACKEND_PID" "$FRONTEND_PID"
    exit 0
  fi
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "Erreur: démarrage Backend échoué." >&2
    tail -n 30 "$ROOT_DIR/logs/backend.log" >&2 || true
    exit 1
  fi
  if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    echo "Erreur: démarrage Frontend échoué." >&2
    tail -n 30 "$ROOT_DIR/logs/frontend.log" >&2 || true
    exit 1
  fi
  sleep 0.25
done

echo "Erreur: les services n’ont pas répondu dans le délai imparti." >&2
exit 1
