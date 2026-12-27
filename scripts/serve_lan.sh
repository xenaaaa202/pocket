#!/usr/bin/env bash
# Stage the generated model artifacts into web/model (git-ignored) and serve
# the minimal PWA over LAN HTTP for the first iPhone 6 Safari inference gate.
# HTTPS + iOS-trusted CA offline Service Worker testing is a separate step.
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
WEB="$ROOT/web"
ARTIFACTS="$ROOT/artifacts"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

for name in pocket.bin config.json tokenizer.json; do
    if [ ! -f "$ARTIFACTS/$name" ]; then
        echo "error: missing $ARTIFACTS/$name (pack the model first)" >&2
        exit 1
    fi
done

mkdir -p "$WEB/model"
for name in pocket.bin config.json tokenizer.json; do
    ln -sfn "$ARTIFACTS/$name" "$WEB/model/$name"
done

echo "Staged model artifacts in web/model/ (symlinks into artifacts/)"
echo "Serving $WEB at http://$HOST:$PORT/ (LAN IP: run 'ip -4 -o addr show')"
cd "$WEB"
exec python3 -m http.server "$PORT" --bind "$HOST"
