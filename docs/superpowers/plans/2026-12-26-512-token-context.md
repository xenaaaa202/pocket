# 512-Token Output / 768-Token Context Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement task-by-task.

**Goal:** Allow 512 generated tokens so long answers and complete LaTeX expressions finish, by raising engine context from 256 to 768 positions.

**Architecture:** Static scalar C engine only: grow `POCKET_MAX_SEQ_LEN` to 768, which grows the float32 KV and RoPE tables; raise the fixed Wasm linear memory and memory budget to match. Raise JS `MAX_SEQ_LEN` to 768 and `DEFAULT_MAX_NEW_TOKENS` to 512 with existing context clamping.

**Tech Stack:** C11 freestanding clang wasm32, Deno tests, vanilla ES2017 JS.

**Spec:** User request 2026-12-26: "bump up the tokens like 512 … so that it can even render latex"; preserve existing minimal UI and Wasm ABI.

## Global Constraints

- No SIMD, pthreads, libc/libm, imports, or dynamic Wasm memory (`initial == max`).
- Fixed sequence positions `0..767`; default max new tokens `512`, auto-clamped to remaining context.
- Keep model weights (`artifacts/pocket.bin`, 103,668,480 bytes) unchanged and single-copy streamed.
- Keep all existing tokenizer/ChatML/EOS/Stop/UI behavior and 13 PWA tests green.
- No modern JS syntax (`?.`, `??`, `BigInt`, lookbehind, `for await`, `.finally()`, `globalThis`).

## File Structure

- `scripts/gen_pocket_header.py` + `src/pocket_layout.h` — generated engine sequence limit.
- `src/pocket.h`, `src/pocket.c` — hard limit and 160 MiB static budget; KV/RoPE arrays follow generated constant.
- `build.sh` — fixed 2131-page Wasm memory linked initial=max.
- `web/app.js` — `MAX_SEQ_LEN=768`, `DEFAULT_MAX_NEW_TOKENS=512`, helper clamps.
- `scripts/test_pwa.mjs`, `scripts/smoke_wasm.mjs`, `scripts/parity_wasm.mjs` — unit/wasm gates.
- `scripts/long_context_wasm.mjs` — real-weight gate generating 512 tokens across the old 256-token boundary.

## Review Focus

- Position 767 must evaluate successfully and position 768 must be rejected without touching out-of-bounds memory.
- `maxNewTokensForPrompt(768)` stays `1`; prompts over 768 tokens are rejected before engine init/eval.
- Fixed memory must not grow; footprint must stay within 160 MiB.
- 512-token generation must stay deterministic/finite and finish without corrupting weights or logits.

---

### Task 1: Raise engine and UI limits

- [ ] Update failing assertions in `scripts/test_pwa.mjs` (`MAX_SEQ_LEN=768`, `DEFAULT=512`, clamp cases `(1)=512`, `(257)=512`, `(258)=511`, `(300)=469`, `(768)=1`).
- [ ] Update `scripts/smoke_wasm.mjs` constants (`FOOTPRINT_BYTES=139480576`, `MEMORY_PAGES=2131`, `MAX_SEQ_LEN=768`, budget check 160 MiB) and `scripts/parity_wasm.mjs` (`MAX_SEQ_LEN=768`, memory bytes 2131 pages).
- [ ] Run `deno run --allow-read scripts/test_pwa.mjs`; expect red before implementation.
- [ ] Set max seq to 768 in `scripts/gen_pocket_header.py`; regenerate `src/pocket_layout.h`.
- [ ] Set `POCKET_HARD_MAX_SEQ_LEN=768u`, `POCKET_MEMORY_BUDGET_BYTES=160 MiB` in `src/pocket.h`.
- [ ] Set `WASM_PAGES=2131` in `build.sh`; run `./build.sh`.
- [ ] Set `MAX_SEQ_LEN=768` and `DEFAULT_MAX_NEW_TOKENS=512` in `web/app.js`; keep clamping helper.
- [ ] Run PWA tests, Wasm smoke, and Wasm parity; fix exact footprint/pages if linker output differs and re-assert.
- [ ] Add/run `scripts/long_context_wasm.mjs`: real weights, prefill prompt 1, generate 512 greedy tokens (positions crossing 256 and reaching 512+), assert every eval returns 0, all logits finite, final position < 768; verify `pocket_init(769)` and eval at pos 768 rejected.
- [ ] Run browser smoke with live LAN server (`Thinking...` UI unchanged) and report new size/memory/limits.
