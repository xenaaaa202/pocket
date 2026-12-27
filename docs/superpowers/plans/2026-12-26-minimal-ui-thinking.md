# Minimal Monochrome UI + Thinking State Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Slice 4 panel UI with a black/white/grey terminal-style POCKET page, auto-load on first Enter, show an animated `Thinking...` state, and raise the default output cap from 64 to 128 tokens.

**Architecture:** Keep the zero-dependency classic-script PWA and Wasm ABI unchanged. Update `web/app.js` UI glue to auto-load then generate, add a pure token-budget helper used by the UI, and restructure `web/index.html` to the minimal DOM contract. Bump the Service Worker cache name.

**Tech Stack:** ES2017-compatible vanilla JS, HTML/CSS, Python `http.server` LAN staging, WebAssembly MVP (unchanged).

**Spec:** User-approved design in conversation 2026-12-26 (minimal POCKET/rule/`>` prompt, animated `Thinking...`, 128-token default, tiny stop only while generating).

## Global Constraints

- No modern JS syntax: no `?.`, `??`, `BigInt`, regex lookbehind, `for await`, `.finally()`, or `globalThis`.
- No external dependencies, no build step change; Wasm engine and packed weights unchanged.
- Engine context remains `MAX_SEQ_LEN = 256`; generation auto-clamps to remaining context.
- Default output cap becomes `DEFAULT_MAX_NEW_TOKENS = 128`.
- Existing tokenizer/loader/EOS/Stop parity must remain green.
- LAN HTTP server remains port `8000`, staged symlinks untouched.

## Review Focus

- Pressing Enter before the model is loaded must start loading, keep the prompt, and auto-generate once Ready.
- Enter while busy must not start a duplicate load/generation.
- Stop must cancel generation/prefill after the current Wasm eval and hide itself when idle.
- Error messages must still be visible in the minimal UI.
- `maxNewTokensForPrompt` must clamp long prompts into the 256-token context.

---

### Task 1: 128-token default and pure budget helper

**Files:**
- Modify: `web/app.js` (`DEFAULT_MAX_NEW_TOKENS`, add/expose `maxNewTokensForPrompt`)
- Test: `scripts/test_pwa.mjs`

- [ ] Add failing assertions: `DEFAULT_MAX_NEW_TOKENS === 128`; `maxNewTokensForPrompt(1) === 128`, `(129) === 128`, `(200) === 57`, `(256) === 1`.
- [ ] Run `deno run --allow-read scripts/test_pwa.mjs`; expect failure.
- [ ] Set default to 128 and implement `maxNewTokensForPrompt(promptLength) = Math.max(1, Math.min(DEFAULT_MAX_NEW_TOKENS, MAX_SEQ_LEN - promptLength + 1))`; expose on `PocketApp`.
- [ ] Run tests; expect pass.

### Task 2: Minimal monochrome markup and Thinking UI wiring

**Files:**
- Rewrite: `web/index.html`
- Modify: `web/app.js` (`initUI`, status helpers, loading/generation flow)
- Modify: `web/manifest.json` theme colors to black
- Modify: `web/sw.js` cache name to `pocket-shell-v2`
- Test: `scripts/test_pwa.mjs`

- [ ] Add failing markup contract test: required IDs `status`, `status-text`, `thinking-dots`, `status-progress`, `prompt-form`, `prompt-input`, `stop-button`, `output`; no `load-button`/`generate-button`; stop/status start hidden.
- [ ] Run tests; expect failure against old `index.html`.
- [ ] Rebuild `index.html`: black/white/grey only, `POCKET`, vertical gap, full-width horizontal rule, `>` prompt line with borderless input, hidden status with animated dots, hidden stop button, output `<pre>`, no panels/buttons besides hidden stop.
- [ ] Refactor `initUI`: first Enter starts load if needed with `Thinking` dots + streaming percent, then auto-generates same prompt; cancel flag; Stop hidden until generating; on first token clear status and stream output; visible errors; no extraneous ready/completion messages.
- [ ] Update manifest colors and Service Worker cache name.
- [ ] Run `deno run --allow-read scripts/test_pwa.mjs`; expect 13+ tests passing.
- [ ] Verify forbidden-syntax scan and full Chromium smoke against the live LAN server (load on Enter → Thinking/percent → Ready → auto-generation → expected `2 + 2` output → Stop during second prompt).
- [ ] Update report/status notes; leave changes uncommitted for review unless asked to commit.
