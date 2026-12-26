# POCKET Slice 3 Report — Scalar Wasm Build & ABI Smoke Gate

**Date:** 2026-12-26
**Scope:** Slice 3 only — compile `src/pocket.c` to `web/pocket.wasm` as scalar Wasm MVP, audit imports/exports/features/memory, and run a minimal JS instantiation/ABI smoke script. No PWA shell, tokenizer, manifest, service worker, or HTTPS setup.
**Result:** **ALL PASS** — strict MVP validation succeeds, zero imports, fixed memory `initial == max`, all required exports present, buffer/init/reset bounds pass, and the build is reproducible.

## 0. What now works

- `web/pocket.wasm` is a 14,845-byte freestanding scalar Wasm module compiled from the Slice 2 engine.
- Required ABI plus diagnostic exports are available with zero imports:
  `pocket_get_weights_buf`, `pocket_init`, `pocket_eval_token`, `pocket_get_logits`,
  `pocket_reset_kv`, `pocket_get_memory_footprint`, and `memory`.
- Linear memory is frozen at `1768` pages (`115,867,648` bytes = `110.50 MiB`), with
  `initial == max == 1768`; `memory.grow(1)` is refused.
- `build.sh` reproduces the exact artifact (`SHA-256` stable across rebuilds).
- `scripts/smoke_wasm.mjs` instantiates the module and checks memory sizing, exports,
  buffer bounds, and init/reset behavior.

## 1. Toolchain installed and verified

Installed from Arch repositories:

```text
clang 23.1.7
LLD 23.1.7 (wasm-ld)
wabt 1.0.42 (wasm-validate, wasm-objdump, wasm2wat)
```

`deno 2.9.7` (V8 15.0.245.2) was already present and was used as the JS runtime for the
smoke script; no bundler or Node install was added.

## 2. Files added in this slice

| File | Role |
| :--- | :--- |
| `build.sh` | Reproducible scalar Wasm MVP build: `src/pocket.c` → `web/pocket.wasm`. |
| `web/pocket.wasm` | Built 14,845-byte Wasm module (only file under `web/`). |
| `scripts/smoke_wasm.mjs` | Minimal JS smoke gate run with Deno (instantiate + ABI bounds). |
| `report_4.md` | This Slice 3 report. |

## 3. Build configuration

`build.sh` runs:

```bash
clang --target=wasm32 -O2 -std=c11 -Wall -Wextra -Werror \
  -ffreestanding -fno-builtin -fno-vectorize -fno-slp-vectorize \
  -fno-stack-protector -nostdlib -mcpu=mvp \
  -Wl,--no-entry \
  -Wl,--export=pocket_get_weights_buf \
  -Wl,--export=pocket_init \
  -Wl,--export=pocket_eval_token \
  -Wl,--export=pocket_get_logits \
  -Wl,--export=pocket_reset_kv \
  -Wl,--export=pocket_get_memory_footprint \
  -Wl,--export-memory \
  -Wl,--initial-memory=115867648 \
  -Wl,--max-memory=115867648 \
  -Wl,-z,stack-size=65536 \
  -o web/pocket.wasm src/pocket.c
```

Memory sizing:

| Item | Bytes | Notes |
| :--- | ---: | :--- |
| Static engine footprint (`pocket_get_memory_footprint`) | 115,754,496 (110.39 MiB) | Weights + KV cache + logits + scratch/rodata tables |
| Wasm stack | 65,536 | Explicit `-z stack-size`, placed at address 0 |
| Read-only data segment | 5,695 | Loaded at offset 65,536 |
| **Fixed linear memory** | **115,867,648 (110.50 MiB)** | **1768 pages, initial == max; no runtime growth** |
| Memory above engine footprint | 113,152 | Stack + rodata + alignment headroom |

No pthreads/atomics, no SIMD, no bulk-memory, no dynamic heap allocation, and no
runtime memory growth are configured.

## 4. Wasm audit

Artifact:

```text
size:    14,845 bytes
sha256:  44f14297ede70a4fed325291a6151b58c8627987bfe2428364259e1607f0f728
```

`wasm-objdump -h web/pocket.wasm` sections:

```text
Type, Function, Memory, Global, Export, Code, Data, Custom "name", Custom "producers"
```

- **Imports:** none (`Import` section absent).
- **Memory:** `memory[0] pages: initial=1768 max=1768`.
- **Globals:** one mutable `__stack_pointer`, initial value `65536`.
- **Exports (7 total):** `memory` plus the six required/diagnostic functions listed above.
- **No tables/start/element section.**
- `wasm-validate` with all post-MVP features disabled exits `0`:
  sign-extension, SIMD, saturating float-to-int, mutable-globals, multi-value, tail-call,
  bulk-memory, reference-types, extended-const, relaxed-SIMD, memory64, multi-memory,
  and exceptions; threads are disabled by default (no `--enable-threads`).
- Opcode scan found no `atomic`, `v128`, `memory.copy/fill/init`, `table.*`, `ref.null`,
  `i32.extend*`, or `i64.extend*` instructions.
- Rebuilding with `./build.sh` produced the identical SHA-256.

Build-time `nm -u` was already empty for the Slice 2 production engine; the Wasm binary
performs no imports, confirming no libc/libm dependency slipped into the Wasm build.

## 5. Minimal JS smoke test

Command (run from repo root):

```bash
deno run --allow-read scripts/smoke_wasm.mjs web/pocket.wasm
```

Before building, the smoke script failed with `ENOENT` because `web/pocket.wasm` did not
exist. After `./build.sh`, output was:

```text
PASS validate: 14845 byte wasm
PASS imports: 0
PASS exports: memory + 6 functions
PASS memory: initial=max=1768 pages (115867648 bytes), grow refused
PASS footprint: 115754496 bytes (110.39 MiB), headroom=113152 bytes
PASS weights buffer: ptr=71232, size=103668480, wrong sizes=NULL
PASS logits buffer: ptr=115536208, size=196608
PASS init bounds: invalid rejected, 256 accepted
PASS reset: safe before/after init; eval bounds rejected
SMOKE RESULT: ALL PASS
```

What the smoke script checked:

- `WebAssembly.validate` succeeds; module instantiates with an empty import object.
- Exact export set and kinds (1 memory, 6 functions).
- `memory.buffer.byteLength === 115,867,648`; `memory.grow(1)` fails and does not change
  the buffer size.
- `pocket_get_memory_footprint() === 115,754,496`, within the 128 MiB static budget.
- `pocket_get_weights_buf(103,668,480)` returns a non-NULL 64-byte-aligned pointer entirely
  inside linear memory; `size - 1`, `size + 1`, `0`, and `0xFFFFFFFF` return NULL.
- `pocket_get_logits()` returns a non-NULL 4-byte-aligned pointer with room for
  `49,152 × 4 = 196,608` bytes.
- Sentinel writes to the first and last weight-buffer bytes succeed.
- `pocket_reset_kv()` is safe before and after init.
- `pocket_eval_token` fails before init; `pocket_init(-1)`, `pocket_init(0)`, and
  `pocket_init(257)` fail; `pocket_init(256)` succeeds.
- After init, negative token, token `49152`, position `-1`, and position `256` are rejected.

## 6. Gate checklist

| Requirement | Status |
| :--- | :--- |
| Install/verify `clang`, `lld`/`wasm-ld`, `wabt` | PASS (versions above) |
| Compile `src/pocket.c` → `web/pocket.wasm` with scalar MVP flags | PASS |
| No SIMD, no pthreads/atomics, no bulk-memory assumptions | PASS (strict MVP validate exit 0) |
| Explicitly export required 5 ABI functions + `pocket_get_memory_footprint` + `memory` | PASS |
| Memory sized for static footprint, fixed `initial == max` | PASS (1768 pages, grow refused) |
| Audit imports/exports/features with wabt | PASS (0 imports, 7 exports, MVP only) |
| Minimal JS smoke: instantiate, buffer sizing, init/reset bounds | PASS |
| Reproducible build | PASS (identical SHA-256 on rebuild) |
| No PWA shell / no `web/` feature creep | PASS (only `web/pocket.wasm`) |

## 7. Caveats and remaining risks

1. **No Wasm inference test yet:** the smoke script intentionally does not load
   `artifacts/pocket.bin` or call `pocket_eval_token` with real weights; Slice 3 proves the
   module validates, instantiates, and enforces its ABI/memory boundaries. Full JS+
   tokenizer+Wasm output parity remains for Slice 4/device testing.
2. **iPhone 6 memory risk is still unverified:** the fixed 110.50 MiB linear memory plus
   WebKit/JS overhead still needs empirical jetsam testing on iOS 12.5.8 Safari. This slice
   only confirms the Wasm-side allocation and fixed-size policy.
3. **Runtime is V8/Deno, not WebKit:** Safari compatibility is supported statically by
   strict Wasm MVP validation, but actual iOS 12.5.8 WebKit behavior is untested.
4. **No PWA/HTTPS work:** `web/` contains only `pocket.wasm`; there is no `index.html`,
   `app.js`, `manifest.json`, or `sw.js`. Service Worker/offline testing still requires
   HTTPS with an iOS-trusted certificate.
5. **Stack headroom:** 64 KiB is configured and `wasm-ld` encodes it; no Wasm eval call
   exercised deep stack use in this slice, though the same code passed native tests.

## 8. Git status at Slice 3 completion

- Slice 2 baseline is committed and pushed: `a6eaed7 Slice 2: add native scalar engine and parity gate`.
- Slice 3 files are intentionally **uncommitted** pending review:
  `build.sh`, `scripts/smoke_wasm.mjs`, `web/pocket.wasm`, `report_4.md`.
- `report_2.md` remains untouched and untracked.
- Ignored artifacts (`artifacts/`, `models/`) are unchanged and untracked.

Awaiting review/direction before Slice 4.
