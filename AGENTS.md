Here is a complete, ready-to-drop **`SPEC.md` / `AGENTS.md` handoff report** for `opencode` covering the entire **POCKET** project—constraints, verified links, architecture, API contract, and build steps. Copy this straight into your repo on Arch Linux as `AGENTS.md` or `POCKET_SPEC.md` and tell `opencode` to build slice by slice.

---

# Project **POCKET** — Technical Specification & OpenCode Handoff

## 1. Goal & Scope
Build **POCKET**, a zero-dependency, offline-capable Progressive Web App (PWA) that runs a local quantized LLM directly inside **iOS 12.5.8 Safari** on an **iPhone 6** via a **scalar WebAssembly (`.wasm`) C inference engine**.

* **Why PWA + Wasm (not native IPA or iSH):**
  * No macOS/Xcode available on Arch Linux for native iOS compilation/signing.
  * iSH emulates 32-bit x86 (slow + ABI mismatch), whereas Safari runs Wasm directly in WebKit.
* **Non-goal:** Real-time vision (Mirage/VLMs), VPN tunneling (Tailscale cannot run inside a PWA), or full-size coding assistance on the phone.

---

## 2. Target Hardware & Environment Constraints

| Component | Specs & Hard Limits |
| :--- | :--- |
| **Client (iPhone 6)** | Apple A8 (dual-core ARMv8-A, 64-bit), **1 GB LPDDR3 RAM**, **iOS 12.5.8** Safari/WebKit. |
| **WebKit / Wasm Limits** | **NO Wasm SIMD**, **NO pthreads / SharedArrayBuffer**, **NO WebGPU**, aggressive **jetsam** tab termination on RAM spikes, strict Cache Storage / IndexedDB quota limits (~50 MB eviction risk—must be empirically tested on device). |
| **Dev Host (Arch Linux)** | Intel Core **i3-M 370** (no AVX2), **4 GB DDR3 RAM**. Persistent `udev` governor rules (`/etc/udev/rules.d/99-ac-governor.rules`: `performance` on AC, `schedutil` on battery). Keep OpenCode lightweight (no local LLM running on the i3 during dev). |
| **Secondary Workstations** | Acer i5-6200U / 12 GB DDR3 (Arch Linux) for heavier local tasks if needed. |

---

## 3. Verified Model & Reference Links

### Primary Model: `SmolLM2-135M-Instruct` (4-bit GGUF)
* **Parameters:** 135M (instruct-tuned on FineWeb-Edu, FineMath, etc.) — capable of basic Q&A, explanations, and short chat.
* **Format:** ChatML template (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`), 49,152-token BPE vocabulary.
* **Links:**
  * Original Model Card: `[https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)`
  * Quantized GGUF (`bartowski`): `[https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF)`
  * Quantized GGUF (`unsloth`): `[https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF)`
  * Quantized GGUF (`mradermacher`): `[https://huggingface.co/mradermacher/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/mradermacher/SmolLM2-135M-Instruct-GGUF)`

### Reference Toy Benchmark: `one-million-params` (Optional Smoke Test)
* **Why keep it:** 1,006,976 parameters, 5-layer decoder (RMSNorm, RoPE, SwiGLU, tied embeddings), 256-byte UTF-8 vocab (zero tokenizer needed), ~4.04 MB float32 weights + 13 KB Wasm kernel. Great for verifying the iOS 12.5.8 Wasm pipeline *before* loading 100 MB weights.
* **Links:**
  * GitHub Repo: `[https://github.com/HeathLoganCampbell/one-million-params](https://github.com/HeathLoganCampbell/one-million-params)`
  * Live Demo: `[https://heathlogancampbell.github.io/one-million-params/](https://heathlogancampbell.github.io/one-million-params/)`

### Build & Toolchain Reference
* Clang bare-metal `wasm32` (`-nostdlib`, no libc bloat): `[https://danielmangum.com/posts/wasm-wasi-clang-17/](https://danielmangum.com/posts/wasm-wasi-clang-17/)`
* Emscripten standalone Wasm options: `[https://github.com/wasm-micro-runtime/wasm-micro-runtime/blob/main/doc/build_wasm_app.md](https://github.com/wasm-micro-runtime/wasm-micro-runtime/blob/main/doc/build_wasm_app.md)`

---

## 4. Architecture: The 4 Components

1. **PWA Shell (`index.html`, `manifest.json`, `sw.js`):**
   * `manifest.json` uses `"display": "standalone"` for full-screen Home Screen launch (Share → Add to Home Screen on iOS 12).
   * `sw.js` caches app shell; separate test needed to verify if `pocket.bin` (~100 MB) persists offline in Cache Storage or IndexedDB on iOS 12.5.8 without eviction.
2. **JS Translator & Controller (`app.js`):**
   * Implements lightweight **BPE tokenizer** (`vocab.json` + `merges.txt` extracted from GGUF on Arch) and ChatML prompt framing.
   * **Single-copy memory loading:** Streams `pocket.bin` directly into pre-allocated Wasm linear memory (`Uint8Array` view) to avoid doubling peak RAM during initialization.
   * Drives token loop asynchronously (yielding with `setTimeout(0)` / `requestAnimationFrame` between tokens so Safari UI never freezes).
3. **Scalar C → WebAssembly Engine (`src/pocket.c` → `pocket.wasm`):**
   * Pure C, **zero SIMD**, **zero threads**, **no `mmap` / filesystem calls** (browser sandbox).
   * Hard-capped context window: **`MAX_SEQ_LEN = 256` (configurable up to `512`)** to keep KV cache small.
   * Kernels required:
     * Token embedding lookup
     * RMSNorm
     * RoPE (Q/K rotational embeddings)
     * Grouped-Query Attention (GQA) + KV cache
     * SwiGLU MLP
     * **On-the-fly 4-bit block dequantization** (`Q4_0` or `Q4_K` dot product) — never expand full model to float32 in RAM.
     * Temperature / top-k sampling (or greedy argmax for initial parity check).
4. **Offline Weight Packer (`scripts/pack_gguf.py` run on Arch):**
   * Pre-parses `SmolLM2-135M-Instruct-Q4_K_M.gguf` on Arch into:
     * `pocket.bin` (aligned flat binary of quantized tensors only — zero metadata overhead on phone)
     * `tokenizer.json` (compact BPE vocab + merges for `app.js`)
     * `config.json` (exact `n_layers`, `dim`, `n_heads`, `n_kv_heads`, `hidden_dim`, `vocab_size`, `rope_theta`, `norm_eps`).

---

## 5. Repository Layout & C/Wasm API Contract

```text
pocket/
├── AGENTS.md              # This specification
├── scripts/
│   └── pack_gguf.py       # Extracts GGUF -> pocket.bin + tokenizer.json + config.json
├── src/
│   ├── pocket.c           # Scalar C transformer runner (no stdlib / no SIMD)
│   └── test_native.c      # Desktop CLI harness for parity & ASan/UBSan checks
├── web/
│   ├── index.html         # Minimal chat UI
│   ├── manifest.json      # Standalone PWA manifest
│   ├── sw.js              # Offline service worker
│   ├── app.js             # BPE tokenizer + ChatML + Wasm loader + streaming loop
│   └── pocket.wasm        # Compiled scalar wasm32 binary
└── build.sh               # Compiles pocket.c -> web/pocket.wasm + native test
```

### Required Exported Wasm Functions (`src/pocket.c`)
Keep the JS ↔ Wasm ABI minimal:
```c
// Returns pointer in Wasm linear memory where JS should write pocket.bin bytes
uint8_t* pocket_get_weights_buf(uint32_t size_bytes);

// Initializes tensor pointers & resets KV cache; returns 0 on success
int pocket_init(int max_seq_len);

// Runs forward pass for a single token at sequence position `pos`
// Updates internal logits buffer; returns 0 on success
int pocket_eval_token(int token_id, int pos);

// Returns pointer to float32 logits[vocab_size]
float* pocket_get_logits(void);

// Clears KV cache for a new conversation
void pocket_reset_kv(void);
```

### Build Command (Scalar `wasm32`, No SIMD, No Bloat)
```bash
clang --target=wasm32 -O2 -nostdlib \
  -Wl,--no-entry \
  -Wl,--export-all \
  -Wl,--allow-undefined \
  -o web/pocket.wasm src/pocket.c
```
*(If standard math helpers like `expf`/`sqrtf`/`cosf`/`sinf` are needed without `libc`, implement tiny scalar approximations directly in `pocket.c` or compile via `emcc` with `-s STANDALONE_WASM=1 -O2` and zero SIMD flags.)*

---

## 6. Execution Plan for `opencode` (Build in Slices — Never One-Shot)

1. **Slice 1 — Model Verification & Packer (`scripts/pack_gguf.py`):**
   * Inspect the downloaded `SmolLM2-135M-Instruct-Q4_K_M.gguf` tensor names, shapes, and quantization types.
   * Output `config.json`, `tokenizer.json`, and flat `pocket.bin`.
   * *Gate:* Confirm checksum, exact byte offsets, and `n_layers`/`dim`/`vocab_size`.
2. **Slice 2 — Native Scalar C Test (`src/pocket.c` + `src/test_native.c`):**
   * Compile natively on Arch (`gcc -O2 -fsanitize=address,undefined -lm`).
   * Run a greedy 16-token smoke test on `"2 + 2 ="` and `"What happens when water reaches 100 C?"`.
   * *Gate:* Zero NaNs, zero out-of-bounds reads, coherent tokens.
3. **Slice 3 — Scalar Wasm Compile (`web/pocket.wasm`):**
   * Compile `src/pocket.c` to `wasm32` (no SIMD, no pthreads).
   * Verify exported symbols match the API contract above.
4. **Slice 4 — Minimal PWA (`web/`):**
   * Build barebones `index.html`, `manifest.json`, `sw.js`, and `app.js` (BPE + ChatML + streaming DOM output).
   * Serve locally over LAN from Arch:
     ```bash
     cd web && python3 -m http.server 8000 --bind 0.0.0.0
     ```
   * *Gate on iPhone 6 (iOS 12.5.8 Safari):*
     1. Open `http://<arch-lan-ip>:8000`.
     2. Confirm `pocket.wasm` instantiates with zero WebKit errors.
     3. Confirm a 16-token prompt completes without jetsam/tab reload.
     4. Test Share → Add to Home Screen and offline reload persistence.

---

## 7. Quick Prompt to Start `opencode`
Paste this after saving `AGENTS.md`:
> Read `AGENTS.md` carefully. Start ONLY with **Slice 1**: write `scripts/pack_gguf.py` to inspect a `SmolLM2-135M-Instruct` Q4 GGUF file, print exact architecture hyperparameters and tensor quantization types, and export `config.json`, `tokenizer.json`, and a flat `pocket.bin`. Do not write `pocket.c` or `web/` files yet.
