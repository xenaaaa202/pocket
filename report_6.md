# Slice 4 Polish Report — Minimal Monochrome UI, Thinking State, 128-Token Default

Date: 2026-12-26

## 1. Device Gate Result (iPhone 6 / iOS 12.5.8 Safari)

User-confirmed on-device run over LAN HTTP:

- Model loaded successfully into iPhone Safari: vocab `49152`, Wasm footprint
  reported as `110 MiB`.
- Electric-circuit prompt completed in under 2 minutes on the A8:
  `What do you mean by an electric circuit? Explain in one sentence.`
  The model returned a coherent (small-model quality) explanation mentioning a
  battery, resistor, switch, and conductors controlling current flow.
- Follow-up bar-pendulum LaTeX prompt also produced LaTeX text tokens; exact
  formula output was not pasted for verification. Reference check for a uniform
  bar pivoted at one end: `T = 2\pi\sqrt{\frac{2L}{3g}}`; general physical
  pendulum: `T = 2\pi\sqrt{\frac{I}{mgd}}`.
- Closing the page discarded the model from RAM. No offline installation
  exists yet over HTTP: reload re-streams `pocket.bin` from the laptop.

## 2. What Changed

### Minimal monochrome UI (`web/index.html`)

- Black background, white/grey text only; black theme/background in manifest.
- Visible idle page is only:
  - `POCKET` heading
  - vertical gap
  - full-width horizontal rule
  - `>` prompt symbol + borderless single-line input
- Removed visible Load/Generate buttons, panels, cards, labels, progress bar,
  and old status strings.
- Hidden status line with animated `Thinking` dots (`. . .` blinking) and a
  small grey percent while loading/streaming weights.
- Tiny grey `stop` text control appears only while generating, hidden idle/done.
- Output is plain `<pre>` response text below the prompt line.

### Behaviour (`web/app.js`)

- Pressing Enter/Go in the prompt input (or submitting the form):
  - If model is not loaded: starts loading automatically, keeps the prompt in
    the input, displays `Thinking...` + progress `%`, then auto-generates the
    same prompt once ready.
  - If already loaded: starts generation immediately.
  - Duplicate Enter while loading/generating is ignored.
- Prefill/decode display uses `Thinking` dots instead of `Prefilling prompt...`.
- Status clears on first generated token; response streams live below prompt.
- Errors still surface in the hidden status area.
- Stop remains cooperative: cancels after the current synchronous Wasm eval;
  status/output/controls clear and input re-enables.
- Default output cap increased from `64` to `128` via
  `DEFAULT_MAX_NEW_TOKENS = 128`.
- Added `maxNewTokensForPrompt(promptLength)` helper:
  `Math.max(1, Math.min(128, 256 - promptLength + 1))`; auto-clamps long
  prompts to the fixed 256-token engine context.
- Service Worker cache name bumped to `pocket-shell-v2`.

### Docs/plan

- Added `docs/superpowers/plans/2026-12-26-minimal-ui-thinking.md`.
- Added this `report_6.md`.

## 3. Verification

### Automated tests (`scripts/test_pwa.mjs`)

Run: `deno run --allow-read scripts/test_pwa.mjs`

Result: `PWA TEST SUMMARY: 13 passed, 0 failed`

New coverage added:

- `DEFAULT_MAX_NEW_TOKENS === 128`
- `maxNewTokensForPrompt` boundaries: `(1)=>128`, `(129)=>128`,
  `(200)=>57`, `(256)=>1`
- Minimal markup contract: required IDs present, `load-button` and
  `generate-button` removed, status and stop start `hidden`
- Existing tokenizer, ChatML, loader streaming, EOS, cancellation, and max-token
  tests remain green.

### Compatibility scan

- No forbidden modern syntax in `web/app.js`, `web/sw.js`, or `web/index.html`
  (`?.`, `??`, `BigInt`, lookbehind, `for await`, `.finally()`, `globalThis`).
- Manifest JSON valid; `sw.js` parses; Wasm unchanged
  (`SHA-256 44f14297ede70a4fed325291a6151b58c8627987bfe2428364259e1607f0f728`).

### Browser smoke (Chromium + ChromeDriver, live server)

Result: `BROWSER SMOKE 2 RESULT: ALL PASS`

Observed:

- Initial desktop-mobile viewport: title/heading `POCKET`, `>` symbol,
  horizontal rule, black body background `rgb(0,0,0)`, hidden status/stop,
  empty output, zero old buttons.
- Typed `2 + 2 =` and pressed actual Enter key through WebDriver.
- Observed animated state sequence: `Thinking...` → `Thinking... 3%` … `99%` →
  `Thinking...` → live token stream → final `Yes, 2 + 2 equals 4.`.
- Stop was hidden during loading, visible while generating, hidden on
  completion, and input re-enabled.
- Second prompt `What happens when water reaches 100 C?` entered; Stop clicked
  during prefill; returned cleanly with status/stop hidden, empty output, and
  input enabled.

## 4. Current Server / Next Device Action

LAN server is still running with staged symlinks in `web/model/`:

- URL: `http://192.168.1.241:8000/`
- UFW rule allows `8000/tcp` on `wlan0` from `192.168.1.0/24`.
- Static files are read fresh on reload; no server restart required.

Next on iPhone: reload `http://192.168.1.241:8000/`, enter `2 + 2 =`, press
**Go/Enter**, watch `Thinking...` progress, then verify response streams and
the minimal black/white/grey layout matches. Reloading still re-downloads
`pocket.bin` because offline persistence is not implemented.

## 5. Uncommitted Git State

Branch `main` still at `ea6bb1e` (`origin/main`). Slice 4 + polish remain
uncommitted for review:

- Modified: `.gitignore`, `web/app.js`, `web/index.html`, `web/manifest.json`,
  `web/sw.js`
- New: `report_5.md`, `report_6.md`, `docs/superpowers/plans/2026-12-26-minimal-ui-thinking.md`,
  `scripts/parity_wasm.mjs`, `scripts/serve_lan.sh`, `scripts/test_pwa.mjs`
- Pre-existing untracked: `report_2.md` (untouched)
- Ignored: `artifacts/`, `models/`, `web/model/`
