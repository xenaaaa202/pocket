# POCKET

**A zero-dependency, offline-capable PWA that runs a quantized LLM locally inside iOS 12.5.8 Safari on an iPhone 6 — using a scalar WebAssembly C inference engine.**

![CI](https://github.com/xenaaaa202/pocket/actions/workflows/ci.yml/badge.svg)

POCKET packs `SmolLM2-135M-Instruct` Q4_K_M into a flat weight blob, runs a hand-written scalar C engine compiled to Wasm with **no libc, no SIMD, no pthreads, and no imports**, and persists the model on-device in IndexedDB so it survives reboot in Airplane Mode.

**Verified on-device:** iPhone 6 (A8, 1 GB RAM, iOS 12.5.8) loaded the model from local storage after a full reboot with Wi-Fi off and answered a prompt offline.

---

## Why POCKET exists

The target is an iPhone 6 on iOS 12.5.8 — no Wasm SIMD, no `SharedArrayBuffer`, no WebGPU, 1 GB RAM, and jetsam waiting for memory spikes. POCKET is built around those constraints:

- **Pure C → scalar `wasm32`**: freestanding C11, static linear memory, zero imports, 14.8 KB Wasm binary.
- **Quantized weights stay quantized**: on-the-fly dequantization for the mixed GGUF quant types in the packed blob; no float32 expansion of the model.
- **Offline persistence**: 103.7 MB model stored as 25 chunks in IndexedDB with per-chunk + combined FNV-1a checksums; Service Worker caches only the app shell.
- **No native app / Xcode required**: the whole runtime is a local HTTPS PWA installed to the Home Screen.

## What you get

- Minimal black/white/grey chat UI (`index.html` + `app.js`)
- Lightweight BPE tokenizer + ChatML framing in plain ES2017-compatible JS
- Scalar C transformer engine with RMSNorm, RoPE, GQA + KV cache, SwiGLU MLP, and on-the-fly dequantization
- Streaming model loader into pre-allocated Wasm linear memory (no full copy in JS)
- IndexedDB persistence with checksum validation and corrupt-store detection
- Fallbacks: network streaming, **Load from file** (`pocket.bin` from Files app), and RAM-only status if IndexedDB fails
- Diagnostics: build/SW/cache line, storage status, and load provenance (`path=idb|net|file`, pointer, first 4 bytes, nonzero byte count)

---

## Architecture

```text
GGUF (SmolLM2-135M-Instruct Q4_K_M)
  │  scripts/pack_gguf.py  (inspect / pack / verify)
  ▼
artifacts/                 (git-ignored)
  ├── pocket.bin           flat quantized weights, 103,668,480 bytes
  ├── config.json          model hyperparameters
  └── tokenizer.json       BPE vocab + merges
  │
  │  scripts/serve_lan_https.py → stages web/model/ symlinks
  ▼
web/                       PWA shell (static files)
  ├── index.html           minimal UI
  ├── app.js               tokenizer, ChatML, loader, IDB, sampling loop
  ├── sw.js                shell-only Service Worker cache (never pocket.bin)
  ├── pocket.wasm          C engine (src/pocket.c, ~14.8 KB)
  └── manifest.json        standalone PWA manifest
  │
  ▼
iPhone 6 Safari (iOS 12.5.8)
  ├── Service Worker cache: shell
  └── IndexedDB (origin-scoped): model chunks + checksum manifest
```

### Repository layout

```text
.
├── .github/workflows/ci.yml     tests + ES2017 scan + Wasm smoke
├── build.sh                     compile src/pocket.c → web/pocket.wasm
├── scripts/
│   ├── pack_gguf.py             GGUF inspect / pack / verify
│   ├── gen_local_ca.sh          local CA + server cert + iOS mobileconfig
│   ├── serve_lan_http.py        LAN HTTP server (also serves mobileconfig)
│   ├── serve_lan_https.py       LAN HTTPS server (required for Service Worker)
│   ├── test_pwa.mjs             PWA / tokenizer / IDB / loader regressions
│   ├── smoke_wasm.mjs           Wasm exports, memory bounds, ABI gate
│   ├── parity_wasm.mjs          exact greedy parity vs reference tokens
│   └── check_es2017.sh          rejects syntax not supported by iOS 12 Safari
├── src/
│   ├── pocket.c                 scalar C inference engine
│   ├── pocket.h / pocket_layout.h
│   └── test_native.c            native engine harness
└── web/                         minimal PWA runtime
```

---

## Requirements

- **Build host:** Linux with `clang` + `wasm-ld` (LLVM/lld), Python 3, Deno 2.x
- **Device:** iPhone 6 on iOS 12.5.8 (or similar old iOS Safari) for the full offline Flow
- **Model source:** a quantized `SmolLM2-135M-Instruct` GGUF file (for example `SmolLM2-135M-Instruct-Q4_K_M.gguf` from `bartowski`, `unsloth`, or `mradermacher` on Hugging Face)

The packed model in this project is `SmolLM2-135M-Instruct`:

- Upstream: <https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct>
- License: Apache-2.0 (see `THIRD_PARTY_NOTICES.md`)
- Architecture: 30 layers, dim 576, 9 heads / 3 KV heads, head dim 64, hidden dim 1536, vocab 49152, RoPE theta 100000, RMS epsilon 1e-5
- Special tokens: BOS `1`, EOS `2` (`<|im_end|>`), unknown `0` (`<|endoftext|>`, **not** EOS)

---

## Build & Pack

### 1. Compile the Wasm engine

```bash
./build.sh
# → web/pocket.wasm
```

### 2. Pack the GGUF

```bash
# Inspect the source GGUF
python3 scripts/pack_gguf.py inspect models/SmolLM2-135M-Instruct-Q4_K_M.gguf

# Pack into flat artifacts (git-ignored)
python3 scripts/pack_gguf.py pack models/SmolLM2-135M-Instruct-Q4_K_M.gguf --out-dir artifacts

# Optionally verify artifacts against the source GGUF
python3 scripts/pack_gguf.py verify models/SmolLM2-135M-Instruct-Q4_K_M.gguf --out-dir artifacts
```

Expected packed artifact checksum for the reference build:

```text
pocket.bin  size 103,668,480 bytes
sha256      e300f7a03febe3fe02bfee01f10c962eecad13afd836daaec7f9641ed0a567b7
```

`artifacts/`, `models/`, `*.gguf`, and `web/model/` are git-ignored. Do not commit the model binary.

---

## Run on the iPhone 6

### 3. Generate a local CA and server certificate

Use your Arch/Linux host's LAN IP (the examples use `192.168.1.241`):

```bash
./scripts/gen_local_ca.sh 192.168.1.241
# writes certs/pocket_ca.crt, certs/pocket_ca.mobileconfig,
# certs/pocket_server.crt/key (all git-ignored)
```

The server certificate SAN is `DNS:localhost` and `IP:<LAN_IP>`. If your host IP changes, regenerate and reinstall/re-trust the profile.

### 4. Serve the CA profile over LAN HTTP and install it on iOS

```bash
# Temporarily expose the profile (public CA cert only, ignored by git)
cp certs/pocket_ca.mobileconfig web/pocket_ca.mobileconfig

python3 scripts/serve_lan_http.py 8000
```

On the iPhone (connected to the same LAN Wi-Fi):

1. Safari → `http://<LAN_IP>:8000/pocket_ca.mobileconfig`
2. Allow the configuration profile download.
3. **Settings → General → Profiles & Device Management** (iOS 12 label may be **Profiles**) → install **POCKET Local CA Profile**.
4. **Settings → General → About → Certificate Trust Settings** → enable full trust for **POCKET Local CA**.
5. Remove `web/pocket_ca.mobileconfig` from the web root if you no longer need to serve it (optional; it contains no private key).

> Note: **Reset Network Settings** on iOS can reset manually trusted certificates to untrusted. Re-enable trust in Certificate Trust Settings if HTTPS starts warning.

### 5. Start the HTTPS server

Service Workers require a secure context on iOS, so the offline PWA must be loaded over **HTTPS**:

```bash
python3 scripts/serve_lan_https.py 8443
# stages web/model/{pocket.bin,config.json,tokenizer.json} symlinks automatically
```

On the iPhone, open in Safari:

```text
https://<LAN_IP>:8443/
```

Check the build/status line under the controls:

```text
Build v6 / pocket-shell-v6 · https://<LAN_IP>:8443 · SW active (controlled) · caches pocket-shell-v6
```

If it does not show `SW active (controlled)` and `caches pocket-shell-v6`, refresh once and wait a couple seconds.

### 6. Install to Home Screen and make it offline

1. Safari → **Share → Add to Home Screen** from the HTTPS page.
2. Open the **new** Home Screen icon while the laptop server is reachable.
3. Tap **Download / Re-sync model** and wait for:
   `Storage: Local (103.7 MB, 25 chunks)`
4. Prompt `hey` once to confirm a coherent reply and the diagnostic line:
   `Load: path=idb ptr=71232 first4=3219d60d nz=...`
5. Force-close POCKET, turn **Airplane Mode ON**, reboot the iPhone, open the same Home Screen icon, and prompt again. It should load from IDB and answer with no network.

> **iOS 12.5.8 persistence is best-effort, not guaranteed.** Safari keeps PWA shell files in Cache Storage and `pocket.bin` chunks in IndexedDB inside a sandboxed per-origin browser vault — not as ordinary files in the Files app or a permanent app partition. iOS can evict either or both after idle/charging periods, storage pressure, Safari data clearing, or the 7-day script-writable-storage policy. A passing Airplane Mode test right after install does not prove retention later. Check **Settings → Safari → Advanced → Website Data** for the origin; if it is gone, re-sync online from the HTTPS page (or transfer `pocket.bin` to the device yourself and use **Load from file**). Do not keep duplicate Home Screen icons from older origins/ports.
>
> Important: the model is stored per **origin** (scheme + host + port). `http://<LAN_IP>:8000` and `https://<LAN_IP>:8443` have separate storage. Always launch the icon created from the HTTPS page. The old HTTP icon cannot use the Service Worker.

---

## Testing

```bash
# PWA/tokenizer/IndexedDB/loader regressions (no model binary required)
deno run --allow-read scripts/test_pwa.mjs

# Reject syntax/APIs unsupported by iOS 12.5.8 Safari
./scripts/check_es2017.sh

# Wasm ABI, memory bounds, and smoke gate (no model binary required)
deno run --allow-read scripts/smoke_wasm.mjs web/pocket.wasm

# Exact greedy parity against reference tokens (requires artifacts/pocket.bin)
deno run --allow-read scripts/parity_wasm.mjs
```

Expected: `25 passed, 0 failed`; `ES2017 scan PASS`; smoke all-pass; parity 2/2 prompts exact 16/16 greedy tokens each.

The GitHub Actions workflow runs the first three checks. Parity is artifact-gated because `pocket.bin` is not committed.

---

## How loading and persistence work

1. **First load / missing IDB:** `app.js` fetches `pocket.bin` and streams it chunk-by-chunk directly into Wasm linear memory at `pocket_get_weights_buf()`. Each 4 MiB bucket is also written to IndexedDB (`POCKET` database, `weights` store), then a version-2 manifest with per-chunk checksums and a combined checksum is written to `meta`.
2. **Subsequent load / offline:** app checks IndexedDB manifest + byte lengths + FNV-1a checksums for each chunk, rejects/wipes corrupt or partial stores, and copies chunks straight into the pre-allocated Wasm weight buffer.
3. **No double copies:** JS keeps only the current stream chunk; weights live in the single Wasm memory buffer; `pocket_init(256)` validates layout and resets KV state.
4. **Service Worker:** caches only the shell (`index.html`, `app.js`, `manifest.json`, `pocket.wasm`, `model/config.json`, `model/tokenizer.json`). `pocket.bin` is explicitly excluded from Cache Storage and never goes through the SW.
5. **Diagnostics:** storage line reports `Online`, `Local (...)`, `Partial`, `RAM-only`, or `Error`; load line reports `path=idb|net|file`, pointer, first 4 bytes, and nonzero byte count among the loaded weights.

### UI controls

- **Download / Re-sync model** — streams model into live Wasm memory + IndexedDB (invalidates stale state on failure).
- **Clear local model** — wipes IndexedDB weights and resets loaded Wasm state so a fresh sync is required.
- **Load from file** — fallback that reads `pocket.bin` from the Files app into memory and attempts to persist it to IDB.
- **Reload app** — refreshes the page / updates the Service Worker registration.

---

## Known limitations

- **Context:** `MAX_SEQ_LEN = 256`; default max new tokens `128` (clamped by remaining context). The 512-token / 768-context experiment is parked because of iPhone 6 1 GB RAM / jetsam risk.
- **Sampling:** greedy argmax only (no temperature/top-k UI yet).
- **iOS storage is best-effort:** IndexedDB and Service Worker Cache Storage can be evicted independently under storage pressure, idle/charging periods, Safari data clearing, or iOS script-writable-storage expiry. `Load from file` only works if `pocket.bin` has first been copied onto the iPhone into a Files-visible location. Re-sync online from the HTTPS page if storage was cleared.
- **Origin-bound:** model + dedicated shell cache are tied to the exact HTTPS origin (including LAN IP). Changing IP or regenerating certs requires reinstalling the Home Screen icon / re-trusting the CA; offline use of an already-installed icon keeps working only while iOS retains that origin's browser storage.
- **Service Worker install:** install fetches every shell asset before writing the cache and aborts on a missing/non-2xx asset, so a partial shell is not silently activated.
- **Device age:** iPhone 6 CPU is slow; generation is usable but not fast.
- **Non-goals:** real-time vision, VPN tunneling inside a PWA, full-size coding assistance.

---

## Model / artifact distribution

`artifacts/pocket.bin` is **103,668,480 bytes**, above GitHub's 100 MB per-file commit limit, so it is not tracked. To distribute it:

- attach `pocket.bin` + `config.json` + `tokenizer.json` to a GitHub Release (with the SHA-256 above), or
- host the GGUF / packed artifact separately and document the reproducible pack commands above, or
- use the **Load from file** feature on device with a locally copied `pocket.bin`.

Never commit `certs/` (private keys), `artifacts/`, `web/model/`, or `*.mobileconfig`.

---

## License

- POCKET source code (C/Wasm engine, JavaScript PWA, scripts, tests): **MIT** — see `LICENSE`.
- `SmolLM2-135M-Instruct` model and packed weight artifacts: **Apache-2.0** (upstream model); see `THIRD_PARTY_NOTICES.md` and the model card.
- Verify the license/provenance of any third-party GGUF quantization you download.
