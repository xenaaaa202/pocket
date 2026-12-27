# POCKET — Latest Whole-Project Report

**Path:** `/home/xive/Projects/pocket/report_7.md`  
**Branch:** `main` at `ea6bb1e` (Slice 3). Slice 4 polish is implemented but uncommitted.  
**Date:** 2026-12-27

---

## 1. Project in one line

POCKET is a zero-dependency, offline-capable PWA that runs a local quantized SmolLM2-135M-Instruct LLM inside iOS 12.5.8 Safari on iPhone 6 using a scalar WebAssembly C inference engine (no SIMD, no threads, no WebGPU).

---

## 2. Target hardware & hard constraints

| Item | Limit |
|---|---|
| Client | iPhone 6, Apple A8, 1 GB RAM, iOS 12.5.8 Safari/WebKit |
| Wasm | No SIMD, no pthreads/SharedArrayBuffer, no WebGPU, fixed `initial == max` memory |
| Engine | Scalar C, freestanding, no libc/libm, no `mmap`/filesystem |
| Context | `MAX_SEQ_LEN = 256` positions currently; KV cache fixed at 256 |
| JS | ES2017-compatible: no `?.`, `??`, `BigInt`, lookbehind, `for await`, `.finally()`, `globalThis`; classic script loading |
| Weights | Single-copy stream into Wasm linear memory; never buffer full `pocket.bin` in JS |
| RAM risk | iOS jetsam on spikes; Cache Storage/IndexedDB quota ~50 MB eviction risk for 103 MB weights |

---

## 3. Model

- Primary: `SmolLM2-135M-Instruct` Q4 GGUF, ChatML template, 49,152-token BPE vocab.
- Architecture constants: 30 layers, dim 576, 9 heads / 3 KV heads, head_dim 64, kv_dim 192, hidden_dim 1536, vocab 49152, rope_theta 100000, norm_eps ~1e-5, EOS token `2`.
- Reference toy: `one-million-params` (optional smoke test).

---

## 4. Architecture (4 components)

1. **PWA shell:** `index.html`, `manifest.json` (`display: standalone`), `sw.js`.
2. **JS translator/controller:** `app.js` — BPE tokenizer, ChatML framing, single-copy weight stream, async token loop, minimal UI.
3. **Scalar C → Wasm engine:** `src/pocket.c` → `web/pocket.wasm` — embedding lookup, RMSNorm, RoPE, GQA + KV cache, SwiGLU MLP, on-the-fly 4-bit block dequant, JS-side temperature/top-k.
4. **Weight packer:** `scripts/pack_gguf.py` — GGUF → `pocket.bin` + `tokenizer.json` + `config.json`.

### Required Wasm ABI (`src/pocket.c`)
- `pocket_get_weights_buf(size_bytes)` — pointer for JS to stream `pocket.bin`; NULL unless exact size.
- `pocket_init(max_seq_len)` — init tensors/KV/RoPE; returns 0.
- `pocket_eval_token(token_id, pos)` — one forward step; returns 0.
- `pocket_get_logits()` — float32 logits[vocab_size].
- `pocket_reset_kv()` — clear KV cache.
- `pocket_get_memory_footprint()` — diagnostic bytes.

### Build command
```bash
clang --target=wasm32 -O2 -std=c11 -ffreestanding -fno-builtin \
  -fno-vectorize -fno-slp-vectorize -fno-stack-protector -nostdlib \
  -mcpu=mvp -Wl,--no-entry -Wl,--export-memory \
  -Wl,--initial-memory=115867648 -Wl,--max-memory=115867648 \
  -Wl,-z,stack-size=65536 -o web/pocket.wasm src/pocket.c
```
Exports: `memory` + 6 functions; zero imports.

---

## 5. Repo layout & git state

Tracked core: `AGENTS.md`, `POCKET_PROJECT_REPORT.md`, `build.sh`, `scripts/gen_*.py`, `scripts/pack_gguf.py`, `src/*`, `web/pocket.wasm`.

Untracked/uncommitted work: `.gitignore` (modified), `report_2.md` (untouched), `report_3.md`, `report_4.md`, `report_5.md`, `report_6.md`, `docs/superpowers/plans/2026-12-26-minimal-ui-thinking.md`, `docs/superpowers/plans/2026-12-26-512-token-context.md`, `scripts/parity_wasm.mjs`, `scripts/serve_lan.sh`, `scripts/test_pwa.mjs`, `web/app.js`, `web/index.html`, `web/manifest.json`, `web/sw.js`.

Ignored: `artifacts/`, `models/`, `web/model/`. Generated ignored assets: `artifacts/config.json`, `artifacts/tokenizer.json`, `artifacts/pocket.bin` (103,668,480 bytes).

**Important inconsistency to fix before running gates:** the drafted 512-token slice edited `test_pwa.mjs`, `smoke_wasm.mjs`, `parity_wasm.mjs`, `gen_pocket_header.py`, `pocket.h`, `build.sh`, `test_native.c`, and `app.js` to expect `MAX_SEQ_LEN=768` / `DEFAULT_MAX_NEW_TOKENS=512`, but `pocket_layout.h` was not regenerated and `web/pocket.wasm` was not rebuilt. Existing code is still 256 / 128, so those gates currently fail. Either complete the 512 slice or revert those test/header/build edits before running the gate.

---

## 6. Slice status

### Slice 1 — packer — done
`scripts/pack_gguf.py` inspects GGUF tensors/shapes/quant types and emits `config.json`, `tokenizer.json`, flat `pocket.bin`. Checksums, byte offsets, and `n_layers`/`dim`/`vocab_size` confirmed.

### Slice 2 — native C engine — done
`src/pocket.c` + `src/test_native.c`; greedy 16-token parity exact for both Slice 2 prompts; top-5 max logit diff ~0.00002 / 0.00004; zero NaNs/out-of-bounds; memory footprint 115,754,496 bytes within 128 MiB budget; `pocket_init(256)` accepted, 257+ rejected.

### Slice 3 — scalar Wasm MVP — done, pushed at `ea6bb1e`
`web/pocket.wasm` is 14,845 bytes, fixed 1768 pages = 115,867,648 bytes, zero imports, 7 exports, smoke gate passed.

### Slice 4 — minimal PWA UI — implemented, uncommitted
- `web/index.html`: black/white/grey only; `POCKET`, gap, long horizontal rule, `>` prompt input; no load/generate buttons/panels/cards.
- `web/app.js`: Enter/Go submits; first submit auto-loads model; animated `Thinking...` dots with grey progress `%` while loading; tiny grey `stop` visible only while generating; response streams below; errors surface in status area.
- `DEFAULT_MAX_NEW_TOKENS = 128` with `maxNewTokensForPrompt()` clamped to 256-token context.
- `manifest.json` black theme; `sw.js` cache name `pocket-shell-v2`; SW caches shell/config/tokenizer/wasm only, not `pocket.bin`.
- Tests: `scripts/test_pwa.mjs` was 13/13 at 128/256 before the 512 edits.
- Browser smoke passed: real Enter → `Thinking...` → progress → `Yes, 2 + 2 equals 4.`; Stop during prefill returned cleanly.

### Slice 5 — HTTPS/offline — not started
Planned: iOS-trusted CA/HTTPS, Service Worker + Add to Home Screen, chunked `pocket.bin` persistence, airplane-mode/laptop-off test.

### 512-token output request — planned, not implemented
User asked to raise output to 512 tokens so long answers/LaTeX can finish. Plan at `docs/superpowers/plans/2026-12-26-512-token-context.md`: raise context to 768, default to 512, KV/RoPE tables grow 3x, footprint approx 139,480,576 bytes, Wasm memory 2131 pages = 139,657,216 bytes, 160 MiB budget. Not yet built.

---

## 7. Device verification (iPhone 6 / iOS 12.5.8 Safari)

- Reached `Ready — vocab 49152, Wasm footprint 110 MiB` over LAN HTTP.
- Electric-circuit prompt completed on-device in under 2 minutes; coherent small-model answer.
- Bar-pendulum LaTeX prompt produced raw LaTeX text (not rendered); exact formula not verified because exact model output was not pasted.
- Reference checks: uniform bar pivoted at one end `T = 2π√(2L/3g)`; general physical pendulum `T = 2π√(I/mgd)`.
- Closing the page discards the ~110.5 MiB Wasm memory/weights; reload re-streams `pocket.bin` until Slice 5 persistence.

---

## 8. LAN / environment

- Server: `scripts/serve_lan.sh`, URL `http://192.168.1.241:8000/`; UFW rule allows `8000/tcp` on `wlan0` from `192.168.1.0/24`.
- Laptop Wi-Fi IP observed `192.168.1.241/24`; iPhone observed `192.168.1.208`; SSID `ALHN-0F08`, channel 11.
- Server was running under `scripts/serve_lan.sh`; the background server process was restarted/cancelled in this session, so restart it with `./scripts/serve_lan.sh` before device testing.
- Router-laptop environment notes: no sshd on router; both laptops hostname `archlinux`; use `cat /proc/sys/kernel/hostname` and `ip -4 addr`; `~/Desktop/system/` has lab docs.

---

## 9. Next actions

1. Decide: finish the drafted 512-token slice **or** revert the 768/512 test/build edits so existing 128/256 gates pass.
2. If doing 512: regenerate `src/pocket_layout.h`, run `./build.sh`, rerun `test_pwa.mjs`, `smoke_wasm.mjs`, `parity_wasm.mjs`, add/run a long-context Wasm gate generating 512 tokens across the old 256 boundary, then browser smoke.
3. Otherwise proceed to Slice 5: HTTPS + iOS-trusted CA, SW/Add to Home Screen, chunked `pocket.bin` persistence, airplane-mode/laptop-off test.
4. iPhone: reload `http://192.168.1.241:8000/` after any `web/app.js` change; expect `POCKET` → rule → `>` input → `Thinking...` on Enter.
5. Still need: user’s exact bar-pendulum LaTeX output to verify the formula.

Next: choose 512-token completion vs reverting to the passing 128/256 gate, then run the corresponding verification command.