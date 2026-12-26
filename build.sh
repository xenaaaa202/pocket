#!/usr/bin/env bash
# Build the scalar WebAssembly inference engine for web/pocket.wasm.
# Slice 3 only: no PWA shell or JS tokenizer files are produced here.
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
CC="${CC:-clang}"

# wasm32 memory is committed at link time. 1768 pages = 115,867,648 bytes,
# which covers the 115,754,496-byte static engine footprint plus 64 KiB stack
# and ~5.7 KiB of read-only layout data. initial == max prevents runtime growth.
WASM_PAGES=1768
WASM_MEMORY_BYTES=$((WASM_PAGES * 65536))
WASM_STACK_BYTES=65536

for tool in "$CC" wasm-ld; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "error: missing required tool: $tool" >&2
        exit 1
    fi
done

mkdir -p "$ROOT/web"

"$CC" \
    --target=wasm32 \
    -O2 \
    -std=c11 \
    -Wall -Wextra -Werror \
    -ffreestanding \
    -fno-builtin \
    -fno-vectorize \
    -fno-slp-vectorize \
    -fno-stack-protector \
    -nostdlib \
    -mcpu=mvp \
    -Wl,--no-entry \
    -Wl,--export=pocket_get_weights_buf \
    -Wl,--export=pocket_init \
    -Wl,--export=pocket_eval_token \
    -Wl,--export=pocket_get_logits \
    -Wl,--export=pocket_reset_kv \
    -Wl,--export=pocket_get_memory_footprint \
    -Wl,--export-memory \
    -Wl,--initial-memory="$WASM_MEMORY_BYTES" \
    -Wl,--max-memory="$WASM_MEMORY_BYTES" \
    -Wl,-z,stack-size="$WASM_STACK_BYTES" \
    -o "$ROOT/web/pocket.wasm" \
    "$ROOT/src/pocket.c"

size="$(wc -c < "$ROOT/web/pocket.wasm" | tr -d '[:space:]')"
printf 'Built %s: %s bytes, memory initial=max=%s pages (%s bytes), stack=%s bytes\n' \
    "web/pocket.wasm" "$size" "$WASM_PAGES" "$WASM_MEMORY_BYTES" "$WASM_STACK_BYTES"
