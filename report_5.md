# Slice 4 Report — Real-Weight Wasm Parity and Minimal ES2017 PWA

Date: 2026-12-26

## 1. Slice 3 Commit Status

Slice 3 was verified and committed/pushed before Slice 4 work began.

- Commit: `ea6bb1e` — `Slice 3: compile scalar Wasm MVP and add smoke gate`
- Pushed to `origin/main` (`a6eaed7..ea6bb1e`).
- Committed files: `build.sh`, `scripts/smoke_wasm.mjs`, `web/pocket.wasm`,
  `report_4.md`.
- `report_2.md` and ignored `artifacts/` / `models/` were left untouched.
- Slice 3 re-check before commit: strict Wasm MVP validation passed, smoke
  gate `ALL PASS`, `web/pocket.wasm` SHA-256 unchanged at
  `44f14297ede70a4fed325291a6151b58c8627987bfe2428364259e1607f0f728`.

## 2. Headless Deno Wasm Real-Weight Parity

Added `scripts/parity_wasm.mjs`. It loads `web/pocket.wasm`, creates the
instance, writes `artifacts/pocket.bin` directly into the Wasm linear-memory
weight buffer returned by `pocket_get_weights_buf(103668480)`, runs
`pocket_init(256)`, prefills both committed test prompts, and compares:

- Greedy 16-token output IDs against `src/reference_expected.h`
- First-step top-5 IDs and float32 logits against the Slice 2 reference
  (max absolute difference gate: 0.25)

Command run from repo root:

```bash
deno run --allow-read scripts/parity_wasm.mjs \
  web/pocket.wasm artifacts/pocket.bin \
  src/test_prompts.h src/reference_expected.h
```

Result: `PARITY RESULT: ALL PASS (2/2 prompts, 16/16 tokens each)`

```text
Loaded 103668480 weight bytes directly into Wasm memory at offset 71232
prompt 1 (2 + 2 =):
  top5 IDs: 10539(33.4562) 57(33.2354) 504(32.7691) 34(32.6159) 2068(32.4420)
  max top5 diff vs reference: 0.0000228412
  generated IDs: 10539 28 216 34 1232 216 34 16473 216 36 30 2 198 2 1 9690
  reference IDs: 10539 28 216 34 1232 216 34 16473 216 36 30 2 198 2 1 9690
  PASS prompt 1: exact 16/16 greedy token parity
prompt 2 (What happens when water reaches 100 C?):
  top5 IDs: 2427(34.4387) 3473(33.4168) 12615(32.8730) 1653(32.4132) 788(30.9928)
  max top5 diff vs reference: 0.0000420015
  generated IDs: 2427 913 9732 216 33 32 32 4742 51 28 357 29177 253 980 1217 46594
  reference IDs: 2427 913 9732 216 33 32 32 4742 51 28 357 29177 253 980 1217 46594
  PASS prompt 2: exact 16/16 greedy token parity
PARITY RESULT: ALL PASS (2/2 prompts, 16/16 tokens each)
```

This confirms the compiled scalar Wasm engine produces the same first-step
logits and greedy sequence as both the native C harness and the independent
numpy reference when using the real packed weights.

## 3. Minimal PWA (`web/`)

New files:

- `web/index.html` — minimal mobile-friendly single-turn chat shell:
  Load Model button, progress bar/status line, prompt textarea, Generate
  submit button, Stop button, output `<pre>`. Includes iOS standalone meta tags
  and `manifest.json` link. No external dependencies.
- `web/manifest.json` — standalone PWA manifest with relative `start_url` and
  `scope`, dark theme/background colors, portrait orientation.
- `web/app.js` — classic IIFE script (no bundler, exposes
  `window.PocketApp` for tests) containing:
  - SmolLM GPT-2 byte-level BPE tokenizer
  - SmolLM digit-splitting pre-tokenization parity
  - Control/special-token splitting and UTF-8 byte decoding
  - ChatML framing with the committed system prompt
  - Single-copy weight loader using `response.body.getReader()` and writing
    each chunk directly into the fixed Wasm memory view; rejects
    Content-Length mismatches, truncated streams, and oversized chunks
  - Greedy generation loop with prefill/decode yields (`setTimeout(0)`),
    EOS stop (token 2), max-new-token cap, and cooperative cancellation
  - UI wiring for loading, generation, progress/status updates, Stop button,
    and secure-context-only Service Worker registration
- `web/sw.js` — app-shell cache for `./`, `index.html`, `app.js`,
  `manifest.json`, `pocket.wasm`, `model/config.json`, `model/tokenizer.json`.
  `pocket.bin` is intentionally not precached/cached here; offline weight
  persistence remains the separate HTTPS/iOS quota test.

Staged model artifacts are exposed to the web root through `scripts/serve_lan.sh`:

- Creates git-ignored `web/model/` symlinks to `artifacts/pocket.bin`,
  `artifacts/config.json`, and `artifacts/tokenizer.json`.
- Serves `web/` over LAN HTTP on `0.0.0.0:8000` by default.
- `.gitignore` now ignores `web/model/`; artifacts themselves are untouched.

## 4. JS Unit/Parity Tests (`scripts/test_pwa.mjs`)

Run from repo root:

```bash
deno run --allow-read scripts/test_pwa.mjs
```

Result: `PWA TEST SUMMARY: 11 passed, 0 failed`

Covered behaviors:

1. `PocketApp` global API exports.
2. Exact ChatML prompt framing for `"2 + 2 ="`; both smoke prompts tokenize to
   the exact committed Slice 2 prompt IDs from `src/test_prompts.h`.
3. SmolLM BPE + digit-splitting parity on varied strings: punctuation,
   contractions, digits (`100`, `2026`, `12345`, `3.14159`), repeated spaces,
   leading/trailing whitespace, newlines, Unicode text (`Café naïve — 日本語`),
   emoji, underscores, and `<|im_start|>`/`<|im_end|>` special tokens.
   Expected IDs were independently generated with the Python GPT-2 tokenizer
   used by the packer; decode round-trips match each input.
4. Decoding the Slice 2 greedy generated IDs yields:
   - `Yes, 2 + 2 equals 4.`
   - `When water reaches 100°C, it undergoes a process called sublim`
5. Weight loader streams chunks into one Wasm-memory view; fake response
   deliberately has no `arrayBuffer()`/`json()` method. Progress totals and
   bad Content-Length / truncated / oversized stream rejection are asserted.
6. Generation stops on EOS token 2 without emitting or evaluating it; eval
   call order is exactly `reset`, prefill tokens, then generated tokens.
7. Stop/cancel during decode returns `{cancelled: true, stopReason:
   "cancelled"}` and skips the next Wasm eval.
8. Stop/cancel during prompt prefill stops before the next prefill eval.
9. `maxNewTokens` cap stops before evaluating the final generated token.

## 5. Real Browser Smoke (Full Load + Inference + Stop)

Ad-hoc ChromeDriver smoke against the served LAN HTTP app on Chromium 154
(not committed; verification only). It exercised the actual DOM and files
served at `http://127.0.0.1:8000/`:

1. Page loaded; initial status `Idle — tap Load Model to begin.`
2. Clicked `Load Model`; status progressed through config/tokenizer/Wasm
   instantiation and `Streaming pocket.bin... 1%..97%` to
   `Ready — vocab 49152, Wasm footprint 110 MiB. Enter a prompt.`
3. Entered `2 + 2 =`, clicked Generate; prefill progress reached `35/35`,
   generation stopped at EOS after 11 tokens, output was exactly
   `Yes, 2 + 2 equals 4.` with final status
   `Done — EOS after 11 token(s).`
4. Entered `What happens when water reaches 100 C?`, clicked Generate, then
   clicked Stop during prefill; final status was
   `Stopped after 0 token(s).`

Result: `BROWSER SMOKE RESULT: ALL PASS`

All HTTP endpoints checked from Arch returned HTTP 200 with expected types
and lengths, including `pocket.wasm` as `application/wasm` (14,845 bytes),
`model/tokenizer.json` (1,180,330 bytes), and `model/pocket.bin`
(103,668,480 bytes).

## 6. ES2017 / iOS 12 Compatibility Audit

- Static forbidden-pattern scan passed for `app.js`, `sw.js`, and
  `index.html`: no optional chaining (`?.`), nullish coalescing (`??`),
  `BigInt`, regex lookbehind (`(?<=` / `(?<!`), `for await`, `.finally()`, or
  `globalThis`.
- Uses ES2017 `async`/`await`, classic `<script>` loading, `Map`-free plain
  objects, `TextEncoder`/`TextDecoder`, `fetch`, and `ReadableStream` via
  `response.body.getReader()`.
- SmolLM pre-tokenization uses the tokenizer document's regex with Unicode
  property escapes (`\p{L}`, `\p{N}`) and digit splitting with `\p{Nd}`.
  These regex features are supported by Safari 11.1+ (iOS 12.5.8 is Safari
  12.x), but are not ES2017-only syntax; they are required for tokenizer
  parity with the packed tokenizer metadata.
- Service Worker registration is skipped on plain LAN HTTP and only attempted
  on HTTPS or localhost, preventing expected insecure-context errors during
  the first device gate.

## 7. Current Runtime / LAN URL

`scripts/serve_lan.sh` is running in the background on the router laptop.
Current LAN address (`wlan0`): `192.168.1.241`.

- URL: `http://192.168.1.241:8000/`
- Restart if needed:

```bash
cd /home/xive/Projects/pocket
./scripts/serve_lan.sh
```

Latest local checks: `curl` to `http://192.168.1.241:8000/` returned HTTP 200.

### LAN access fix (post-slice discovery)

The first iPhone 6 attempt timed out because `ufw` was active with default
`deny (incoming)`. Existing allow rules referenced the old `enp19s0` LAN
(down) and `192.168.18.0/24`, while the current Wi-Fi subnet is
`192.168.1.0/24`. Kernel logs showed repeated drops:

```text
[UFW BLOCK] IN=wlan0 SRC=192.168.1.208 DST=192.168.1.241 PROTO=TCP SPT=... DPT=8000 SYN
```

Fix applied (persistent in ufw):

```bash
printf '\n' | sudo -S ufw allow in on wlan0 \
  from 192.168.1.0/24 to any port 8000 proto tcp comment 'POCKET LAN HTTP'
```

Current status rule: `[7] 8000/tcp on wlan0 ALLOW IN 192.168.1.0/24
# POCKET LAN HTTP`. This exposes only port 8000/tcp on `wlan0` from the local
Wi-Fi subnet.

## 8. Verification Gaps / Next Device Gate

Still unverified (require actual iPhone 6 / iOS 12.5.8 Safari and/or HTTPS):

1. **First LAN HTTP iPhone gate:** Open `http://192.168.1.241:8000/` in Safari
   on iPhone 6, tap `Load Model`, wait for `Ready`, enter `2 + 2 =`, tap
   `Generate`. Expected response: `Yes, 2 + 2 equals 4.` and status
   `Done — EOS after 11 token(s).`
2. **Jetsam and performance:** Fixed Wasm memory is 1,768 pages
   (115,867,648 bytes / 110.50 MiB) `initial == max`. Actual iPhone 6 A8
   scalar-Wasm token speed and Jetsam headroom are unmeasured.
3. **Stop responsiveness on A8:** Stop is cooperative and takes effect after
   the current synchronous Wasm eval returns; expected latency is one eval
   step.
4. **HTTPS / iOS-trusted CA / Service Worker / Add to Home Screen:** not set
   up yet. Service Worker precaching of the small app shell (config/tokenizer
   included) and offline reload need an HTTPS secure context with an
   iOS-trusted certificate. `pocket.bin` offline persistence/cache quota is
   intentionally separate.
5. **Sampler scope:** Current PWA uses greedy argmax only, matching Slice 2
   parity. Temperature/top-k sampling is not implemented in this minimal
   slice.
6. **Single-turn UI:** Each Generate resets KV and replaces the previous
   output; multi-turn history/UI polish is out of scope.

## 9. Git State (Uncommitted Slice 4 Work)

Branch: `main` at `ea6bb1e` (tracks `origin/main`). Slice 4 changes are left
uncommitted for review, matching the slice review workflow:

- Modified: `.gitignore` (adds `web/model/`)
- New: `report_5.md`, `scripts/parity_wasm.mjs`, `scripts/serve_lan.sh`,
  `scripts/test_pwa.mjs`, `web/app.js`, `web/index.html`,
  `web/manifest.json`, `web/sw.js`
- Pre-existing untracked: `report_2.md` (untouched)
- Ignored/generated: `artifacts/`, `models/`, `web/model/` symlinks

Next action: on iPhone 6 Safari open `http://192.168.1.241:8000/`, tap
`Load Model`, and try `2 + 2 =`.
