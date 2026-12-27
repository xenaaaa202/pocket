#!/usr/bin/env bash
# Fail if web runtime code uses syntax/APIs unsupported by iOS 12.5.8 Safari.
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"

status=0
for pat in '?.' '??' 'BigInt' '(?<=' '(?<!' 'for await' '.finally(' 'globalThis'; do
    if grep -nF -- "$pat" web/app.js web/sw.js; then
        echo "FORBIDDEN: $pat" >&2
        status=1
    fi
done

if [ "$status" -ne 0 ]; then
    echo "ES2017 scan FAIL" >&2
    exit 1
fi
echo "ES2017 scan PASS"
