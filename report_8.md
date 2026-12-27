# POCKET — Latest Whole-Project Report

**Path:** `/home/xive/Projects/pocket/report_8.md`  
**Branch:** `main` at `ea6bb1e` (Slice 3). Slice 4 polish implemented but uncommitted.  
**Date:** 2026-12-27

---

## 1. Project in one line

POCKET runs a local quantized SmolLM2-135M-Instruct LLM inside iOS 12.5.8 Safari on iPhone 6 via scalar WebAssembly — zero dependency, offline-capable PWA, no SIMD, no threads, no WebGPU.

---

## 2. What works right now (verified)

- iPhone 6 reached `Ready — vocab 49152, Wasm footprint 110 MiB` over LAN HTTP at `http://192.168.1.241:8000/`.
- Prompt `What do you mean by an electric circuit? Explain in one sentence.` completed entirely on-device in under 2 minutes with a coherent small-model answer.
- Bar-pendulum prompt produced raw LaTeX text tokens (formula not yet verified against model output — see open items).
- Minimal black/white/grey UI: `POCKET` → blank gap → long horizontal rule → `>` prompt input → Enter triggers auto-load → animated `Thinking...` dots with grey progress `%` → response streams below; tiny grey `stop` visible only while generating.
- Default max output: `128` tokens, auto-clamped to the 256-token engine context.
- `pocket.bin` (103,668,480 bytes) streams single-copy directly into Wasm linear memory; never buffered in JS.
- LAN server running (PID `22854`) on `0.0.0.0:8000`; UFW rule allows `8000/tcp` on `wlan0` from `192.168.1.0/24`.
- Closing the page discards the ~110 MiB Wasm memory/weights; reload re-streams `pocket.bin` from the laptop (offline persistence not yet implemented).

---

## 3. All slice status

| Slice | Component | Status |
|---|---|---|
| Slice 1 | GGUF packer → `config.json`, `tokenizer.json`, flat `pocket.bin` | Done |
| Slice 2 | Native scalar C engine + parity gate | Done — exact 16/16 greedy token parity on both prompts; zero NaNs/OOB; 115,754,496-byte footprint within 128 MiB budget |
| Slice 3 | Scalar Wasm MVP | Done — pushed at `ea6bb1e`; 14,845-byte `web/pocket.wasm`, fixed 1768 pages = 115,867,648 bytes, zero imports, 7 exports |
| Slice 4 | Minimal PWA UI + `Thinking...` state + 128-token default | Implemented + device-tested; uncommitted for review |
| Slice 5 | HTTPS + iOS-trusted CA + SW/Add to Home Screen + chunked `pocket.bin` persistence + airplane-mode test | Not started |
| 512-token output request | Drafted plan at `docs/superpowers/plans/2026-12-26-512-token-context.md`; edits reverted back to working 128/256 build | Not implemented — reverted for stability |

---

## 4. Gate results (all green)

- `scripts/test_pwa.mjs`: 13 passed, 0 failed (tokenizer parity, ChatML IDs, decode, loader streaming/rejections, EOS token `2`, cancellation during prefill/decode, max-token cap, minimal UI markup, `DEFAULT_MAX_NEW_TOKENS === 128`, clamp boundaries `(1)=128`, `(129)=128`, `(200)=57`, `(256)=1`)
- `scripts/smoke_wasm.mjs`: wasm validate/imports/exports/memory/footprint/weights/logits/init/reset — all pass; memory initial == max, grow refused
- `scripts/parity_wasm.mjs`: exact 16/16 greedy token parity on `2 + 2 =` and `What happens when water reaches 100 C?`; top-5 max logit diff `0.0000228412` / `0.0000420015`; `pocket.bin` loaded at offset `71232`
- ES2017 scan on `web/app.js`, `web/sw.js`, `web/index.html`: pass (no `?.`, `??`, `BigInt`, lookbehind, `for await`, `.finally()`, `globalThis`)
- Manifest JSON valid; Service Worker cache name `pocket-shell-v2`

---

## 5. Model & architecture

**Model:** `SmolLM2-135M-Instruct` Q4 GGUF, ChatML template, BPE tokenizer, 49,152-token vocab, EOS token `2`.

**Architecture constants:** 30 layers, dim 576, 9 heads / 3 KV heads, head_dim 64, kv_dim 192, hidden_dim 1536, vocab 49152, rope_theta 100000, norm_eps ~1e-5.

**Engine:** scalar C, freestanding, no libc/libm, no `mmap`/filesystem; on-the-fly block dequantization (Q5_0/Q8_0/Q4_K/Q6_K/F32); static KV cache and scratch; tied embeddings for lookup and output projection; JS-side temperature/top-k sampling.

**Required Wasm ABI:** `pocket_get_weights_buf`, `pocket_init`, `pocket_eval_token`, `pocket_get_logits`, `pocket_reset_kv`, `pocket_get_memory_footprint`; exports `memory` + 6 functions; zero imports.

---

## 6. Repo layout & git state

**Tracked core:** `AGENTS.md`, `POCKET_PROJECT_REPORT.md`, `build.sh`, `scripts/gen_*.py`, `scripts/pack_gguf.py`, `src/*`, `web/pocket.wasm`.

**Untracked/uncommitted:** `.gitignore` (modified), `report_2.md` (untouched per instruction), `report_3.md`, `report_4.md`, `report_5.md`, `report_6.md`, `report_7.md`, `report_8.md`, `docs/superpowers/plans/2026-12-26-minimal-ui-thinking.md`, `docs/superpowers/plans/2026-12-26-512-token-context.md`, `scripts/parity_wasm.mjs`, `scripts/serve_lan.sh`, `scripts/test_pwa.mjs`, `web/app.js`, `web/index.html`, `web/manifest.json`, `web/sw.js`.

**Ignored:** `artifacts/`, `models/`, `web/model/`. Generated ignored assets: `artifacts/config.json`, `artifacts/tokenizer.json`, `artifacts/pocket.bin`.

**Important:** `report_2.md` and ignored `artifacts/`/`models/` must remain untouched on commit.

---

## 7. LAN / environment

- Server: `./scripts/serve_lan.sh`, URL `http://192.168.1.241:8000/`
- UFW rule: `allow in on wlan0 from 192.168.1.0/24 to any port 8000 proto tcp comment 'POCKET LAN HTTP'`
- Laptop Wi-Fi IP observed `192.168.1.241/24` on `wlan0`, SSID `ALHN-0F08`, channel 11
- iPhone IP observed `192.168.1.208`
- Router-laptop notes: no sshd on router; both laptops hostname `archlinux`; use `cat /proc/sys/kernel/hostname` and `ip -4 addr`; lab docs at `~/Desktop/system/`
- Current background server PID `22854`

---

## 8. Open items

1. Verify bar-pendulum formula when user pastes exact model LaTeX output (reference checks: uniform bar pivoted at one end `T = 2π√(2L/3g)`; general physical pendulum `T = 2π√(I/mgd)`).
2. Finish Slice 5: HTTPS + iOS-trusted CA, Service Worker/Add to Home Screen, chunked `pocket.bin` persistence, airplane-mode/laptop-off test.
3. Optionally complete the drafted 512-token/768-context slice (plan exists but was reverted; would require regenerate `src/pocket_layout.h`, rebuild `web/pocket.wasm` to 2131 pages ≈ 139.6 MB footprint, 160 MiB budget, rerun all gates).

---

## 9. Next action

Reload `http://192.168.1.241:8000/` on the iPhone 6, type `2 + 2 =`, press **Go/Enter**, and verify `Thinking...` → progress `%` → streamed answer. If confirmed, decide whether to commit Slice 4 or proceed to Slice 5.
