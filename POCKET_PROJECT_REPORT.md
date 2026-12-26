# POCKET — Project Assessment & Execution Report

**Prepared by:** OpenCode (implementing agent)
**Date:** 2026-12-26
**Repository:** `/home/xive/Projects/pocket`
**Sources reviewed:** `AGENTS.md` (project specification), `git-setup-sync-status.md`, local Git configuration/state, and host toolchain inspection.

---

## 1. Executive Summary

POCKET is a technically sound and well-scoped project: a zero-dependency PWA that runs a scalar WebAssembly port of a quantized `SmolLM2-135M-Instruct` LLM inside iOS 12.5.8 Safari on an iPhone 6. The architecture (quantized flat weight blob + scalar C/Wasm inference engine + BPE/UI in plain JavaScript) matches the hardware constraints correctly.

**Overall verdict:** Feasible, with several concrete risks that must be addressed before or during implementation rather than discovered late:

1. **PWA offline behavior cannot be tested over plain LAN HTTP.** Service Workers require a secure context. The Wasm inference itself can be tested over `http://<lan-ip>:8000`, but Add-to-Home-Screen offline caching needs HTTPS with a certificate trusted by iOS 12.
2. **`pocket.bin` (~91–105 MB depending on quantization) may exceed or clash with iOS 12 Cache Storage / IndexedDB retention limits.** This is an empirical on-device test, and the loader needs a fallback path (e.g., re-fetch from LAN server, or HTTP cache).
3. **The `Q4_K_M` GGUF is likely a mixed-quant file, not a single quantization type.** The engine must support every type present (typically `Q4_K` plus `Q6_K`), or the project should deliberately standardize on `Q4_0`/`Q4_K_S` to reduce kernel surface area.
4. **The Arch dev host is missing the Wasm toolchain.** `clang`, `lld`/`wasm-ld`, `emcc`, `make`, `node`, and `pip` are not installed. `gcc` 16.2.1, `python3` 3.14.8, `uv`, and network access to Hugging Face are available. Slice 1 (Python packer) is not blocked; Slice 3 (Wasm compile) requires installing `clang` + `lld`.
5. **The spec's API contract has a small inconsistency.** Sampling appears in the kernel list, but the exported ABI only returns logits. Recommendation: keep sampling in JavaScript (temperature/top-k/argmax over the logits buffer) and keep the C engine focused on the forward pass and KV cache.

No model file is currently present on the host. The `pocket.bin` artifact must not be committed to Git (GitHub rejects files over 100 MB; the spec's target is ~105 MB for `Q4_K_M`).

---

## 2. Project Understanding

### 2.1 Objective

Deliver an offline-capable PWA that performs local LLM inference on an iPhone 6 (Apple A8, 1 GB RAM, iOS 12.5.8) using:

- **Scalar WebAssembly** (`wasm32`, no SIMD, no threads, no WebGPU)
- **Pure C inference engine** compiled without libc
- **On-the-fly 4-bit dequantization** — weights stay quantized in memory
- **Plain JavaScript** tokenizer, ChatML framing, async generation loop, and chat UI
- **Offline packing script** on Arch Linux that converts GGUF into `config.json`, `tokenizer.json`, and `pocket.bin`

### 2.2 Target Constraints

| Area | Constraint |
| :--- | :--- |
| Client | iPhone 6, Apple A8, 1 GB LPDDR3, iOS 12.5.8 Safari/WebKit |
| Web platform | No Wasm SIMD, no pthreads/SharedArrayBuffer, no WebGPU, strict jetsam tab termination |
| Storage | Cache Storage / IndexedDB quota and eviction risk for a ~100 MB weight file |
| Dev host | Arch Linux, ~3.6 GiB RAM visible (1.6 GiB available at inspection), 4 logical CPUs |
| Model | `SmolLM2-135M-Instruct`, 4-bit GGUF, ChatML template, 49,152-token BPE vocabulary |

### 2.3 Existing Repository State

| Item | State |
| :--- | :--- |
| Branch | `main` (no commits yet) |
| Remote | `git@github.com:xenaaaa202/pocket.git` (`origin`) |
| Git identity | `xenaaaa202 <imherelp51@gmail.com>` |
| Pager | `core.pager=cat` |
| SSH key | `~/.ssh/id_ed25519` present |
| Tracked files | None committed |
| Untracked files | `AGENTS.md`, `git-setup-sync-status.md` |
| Project source | Not yet created (`scripts/`, `src/`, `web/`, `build.sh` do not exist) |
| Model weights on host | None found; Hugging Face reachable (HTTP 200) |
| Python packages | Standard library only (`numpy` not installed); `uv` available |
| C compilers | `gcc` 16.2.1 present; `clang` absent |
| Wasm tooling | `lld` / `wasm-ld` / `emcc` / `wabt` absent |
| Disk | ~93 GB free on `/` |

### 2.4 Available GGUF Candidates (bartowski mirror)

| File | Size |
| :--- | ---: |
| `SmolLM2-135M-Instruct-Q4_0.gguf` | 91.9 MB |
| `SmolLM2-135M-Instruct-Q4_K_S.gguf` | 102.0 MB |
| `SmolLM2-135M-Instruct-Q4_K_M.gguf` | 105.5 MB |
| `SmolLM2-135M-Instruct-Q4_K_L.gguf` | 105.5 MB |
| `SmolLM2-135M-Instruct-IQ4_XS.gguf` | 90.9 MB |

The spec names `Q4_K_M` as the primary target. Before committing to it, the packer inspection in Slice 1 should confirm which tensor quantization types actually appear. If `Q4_K_M` includes `Q6_K` rows (common for output/embedding-adjacent tensors), the C engine must implement both `Q4_K` and `Q6_K` scalar dot products, or the project should pick `Q4_0` (one simple block format, lower risk) for the first working build and add `Q4_K_M` afterward.

---

## 3. Assessment — What I Think

### 3.1 Strengths

- **Correct platform choice.** PWA + scalar Wasm bypasses the Mac/Xcode requirement and avoids iSH's 32-bit x86 emulation overhead. A8 supports Wasm MVP in iOS 12.
- **Correct quantization strategy.** Keeping weights quantized and dequantizing blocks on the fly avoids a float32 expansion of roughly 540 MB (135M × 4 bytes), which would not fit the device. A ~92–105 MB quantized blob plus small activation/KV buffers is the right memory profile.
- **Right scope.** Basic Q&A and short chat with a 135M model at `MAX_SEQ_LEN=256` is realistic; excluding vision and coding-assistant workloads is appropriate.
- **Clean slice plan with explicit gates.** Model verification → native C correctness → Wasm compile → on-device PWA gate is the correct order. Native testing before Wasm avoids debugging two layers at once.
- **Minimal ABI.** Five exported functions with pointer-based buffers is appropriate for a `-nostdlib` Wasm module.

### 3.2 Technical Findings & Risks

#### R1 — Secure context blocks Service Worker over LAN HTTP (High)

The Slice 4 test plan serves the app from `http://<arch-lan-ip>:8000`. On iOS 12 Safari, Service Worker registration requires a secure context; plain HTTP to a LAN IP is not one. Consequences:

- `pocket.wasm` instantiation and `fetch` of `pocket.bin` will work over plain HTTP, so the core inference gate can be tested this way.
- **Offline reload and Service Worker caching will not work over plain HTTP.**
- To test the offline PWA gate, the Arch host must serve HTTPS with a certificate trusted by the iPhone (e.g., a local CA generated on Arch, CA profile installed on iOS, and full trust enabled under Settings → General → About → Certificate Trust Settings). iOS 12 has no "localhost" exception when accessed from another device on the LAN.

**Mitigation:** Split the Slice 4 gate explicitly into (a) HTTP LAN functional test of Wasm/inference, and (b) HTTPS LAN PWA/offline test. Document certificate setup as part of the slice.

#### R2 — Weight-file persistence and iOS storage quota (High)

`pocket.bin` is ~92–105 MB. iOS 12 Cache Storage and IndexedDB are subject to quota limits and eviction; the spec itself flags the ~50 MB risk. Also relevant:

- iOS may evict script-writable storage for sites that have not been recently used, and Cache API storage is not guaranteed for large payloads.
- The first load must stream the file into Wasm memory without creating a second full-size `ArrayBuffer` copy. `Response.body.getReader()` is available in Safari 12; if unavailable, plain `arrayBuffer()` works but doubles peak RAM (~210 MB transiently) and raises jetsam risk.
- `WebAssembly.Memory` growth detaches existing typed-array views. The engine should request a single pre-sized memory at instantiation or use a fixed memory layout so JS never holds stale views. Prefer no runtime `memory.grow` after the weight buffer is exposed.

**Mitigation:** Pre-allocate Wasm memory (initial == maximum), expose a stable weights pointer, stream chunks with a progress indicator, and test persistence empirically on the iPhone 6. Provide a fallback: if offline storage is evicted, fetch from the LAN server again on next start. Do not assume the cache works until measured on device.

#### R3 — Wasm feature set must stay at MVP for iOS 12 (High)

iOS 12.5.8 Safari supports Wasm MVP only. Clang's newer defaults or optional flags can emit post-MVP instructions:

- **Forbidden:** `-msimd128`, pthreads/atomics, bulk memory (`memory.copy`/`memory.fill`), sign-extension ops, non-trapping float-to-int, tail calls, exception handling, multi-value, reference types, or `-matomics`.
- Default `wasm32` code generation is usually MVP, but compiler-rt helpers and linker flags must be checked.
- `-nostdlib` requires providing anything clang lowers to libc/compiler-rt (e.g., 64-bit division helpers, `memcpy`/`memset` if bulk-memory is disabled). Test compilation early and inspect the binary's instruction features.
- `sqrtf`/`fabsf` can lower to Wasm `f32.sqrt`/`f32.abs` without libm; `expf`, `sin`, `cos` need small scalar approximations (or a polynomial/table approach for RoPE and softmax).

**Mitigation:** Compile with an explicit MVP target, verify with `wasm-objdump -x`/`wasm2wat` (install `wabt`), and provide a minimal `memcpy`/`memset`/math module inside `src/` or `pocket.c`. Keep a strict `-Wl,--no-entry --export-all` style or explicit export list matching the ABI.

#### R4 — Toolchain gaps on the dev host (Medium)

Current host capabilities:

- Present: `gcc` 16.2.1, `python3` 3.14.8, `uv`, `curl`, `wget`, `git`.
- Missing: `clang`, `lld`/`wasm-ld`, `emcc`, `make`, `node`, `pip`, `wabt`.

Impact by slice:

- **Slice 1 (Python packer):** No blockers. Use Python standard library only (`struct`, `json`, `hashlib`, `pathlib`, `sys`, `os`) so no package installation is needed.
- **Slice 2 (native C test):** `gcc` is present. Must confirm sanitizer runtime libraries (`-fsanitize=address,undefined`) are installed; if not, install `libasan`/`libubsan` or use `-fsanitize=undefined` only and valgrind-style checks as available.
- **Slice 3 (Wasm):** Requires installing `clang` and `lld` (Arch packages: `clang`, `lld`; optional `wabt` for inspection). `emcc` is not needed if clang + lld works.

**Mitigation:** Install `clang lld wabt` before Slice 3, and keep the packer pure-stdlib so Slice 1 is independently runnable now.

#### R5 — Quantization complexity and row-block padding (Medium)

- `Q4_K_M` typically mixes `Q4_K` and `Q6_K` (and sometimes `Q5_K`) tensors. A single-type `Q4_0` file is significantly simpler and is only ~14 MB smaller than `Q4_K_M` on this model.
- K-quants use a 256-element super-block; the hidden dimension of SmolLM2-135M is expected to be 576, which is not a multiple of 256. The packer and kernel must correctly handle per-row block counts/padding as stored in the GGUF, and align every tensor offset (e.g., 32 bytes) for fast unaligned-safe access. Do not assume row size equals `dim * bytes_per_weight` without accounting for block padding.
- Token embedding/output may be tied; confirm from GGUF metadata rather than assuming.
- Validate exact architecture hyperparameters from GGUF metadata in Slice 1 (expected approximate values: 30 layers, hidden 576, 9 attention heads, 3 KV heads, intermediate 1536, vocab 49152, tied embeddings) and record the authoritative values in `config.json`.

**Mitigation:** Slice 1 must print every tensor's name, shape, GGML type, and byte range. The engine's quant kernel should be implemented per real types found, or the project should choose `Q4_0` for the first end-to-end pass.

#### R6 — Numeric parity and no-libc math (Medium)

With `-nostdlib` there is no libm. Softmax (`expf`), RoPE (`sinf`/`cosf`), and RMSNorm (`sqrtf`) need numerically adequate implementations. Small errors compound across 30 layers and can produce garbage logits while still compiling cleanly.

**Mitigation:** Implement scalar approximations in C with known error bounds, use `__builtin_sqrtf`/`__builtin_fabsf` where Wasm has native instructions, and gate Slice 2 against a deterministic reference (llama.cpp greedy output on the same machine/model if available, or a small float32 Python reference on a short sequence). Check for NaN/Inf in every layer's output during the native test.

#### R7 — Tokenizer and iOS 12 JavaScript compatibility (Medium)

- SmolLM2 uses GPT-2-style byte-level BPE with special ChatML tokens. Tokenization parity with llama.cpp is required or prompts will degrade.
- Extracting `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, token types, and `tokenizer.chat_template` directly from GGUF is more reliable than guessing external tokenizer files.
- iOS 12 Safari supports ES2017-era JavaScript: `let/const`, classes, async/await, `fetch`, `ReadableStream` reader. It **does not** support optional chaining (`?.`), nullish coalescing (`??`), `BigInt` (Safari 14), `replaceAll`, `Array.prototype.at`, `Promise.allSettled`, class fields, or regex lookbehind (Safari 16.4). Unicode property escapes (`\p{L}`) are supported (Safari 11.1+), but the pre-tokenization regex must avoid lookbehind and modern syntax.
- Keep `app.js` free of build steps and target ES2017 explicitly.

**Mitigation:** Add tokenizer round-trip tests (encode → decode) in Python during Slice 1 and mirror a small parity test in JS. Use a GPT-2-style regex pre-tokenizer verified to contain no lookbehind.

#### R8 — Performance and UI responsiveness expectations (Medium)

A 135M-parameter model at ~2 FLOPs/parameter requires ~270 MFLOP per token. Scalar Wasm on an A8 without SIMD is likely on the order of ~0.5–2 seconds per token. A 16-token response could take ~10–30 seconds. Because `pocket_eval_token` is synchronous, one token blocks the main thread; yielding between tokens prevents permanent freezing but not per-token stutter.

**Mitigation:** Set expectations in the UI (progress indicator, cancel/stop button that takes effect between tokens). Keep `MAX_SEQ_LEN=256` for the first pass. Do not add threading or SIMD; neither is available anyway.

#### R9 — ABI and memory-layout decisions to lock down (Low–Medium)

The spec's API is close to complete but leaves a few implementation details open:

- `pocket_get_weights_buf(size_bytes)` implies the Wasm module can allocate/return a buffer. With `-nostdlib` and a fixed memory layout, this should instead be a static region defined by linker symbols (or a bump allocator over a reserved segment). The function should validate `size_bytes` against capacity and return the fixed base pointer.
- The module must export its `memory` so JS can create `Uint8Array`/`Float32Array` views. Export it explicitly.
- `config.json` needs a tensor manifest (name, offset, byte length, shape, quant type) so the C engine can locate each matrix without hard-coding offsets, or the packer must generate a C header with offsets. Recommendation: put a compact `tensors` list in `config.json` (negligible size, no weight-blob overhead) and hard-code the architecture mapping in C.
- Sampling: keep temperature/top-k/argmax in JavaScript over the logits view. This matches the exported ABI, keeps C smaller, and allows UI controls without recompiling.
- `pocket_init(max_seq_len)` should validate against the compile-time `MAX_SEQ_LEN` and zero the KV cache.
- `pocket_eval_token(token_id, pos)` should reject out-of-range token IDs/positions and return nonzero error codes instead of reading out of bounds.

#### R10 — Git and large-artifact hygiene (Low–Medium)

- The repository has no commits yet. `git-setup-sync-status.md` describes the initial push flow.
- `pocket.bin` (~92–105 MB) and the source GGUF (~100+ MB) exceed or approach GitHub's 100 MB file limit and should not be tracked. `.gitignore` should exclude `*.gguf`, generated `web/pocket.bin`, downloaded model assets, and any local build outputs not part of source.
- `AGENTS.md` and `git-setup-sync-status.md` are currently untracked. An initial commit of documentation + `.gitignore` is safe and useful.

### 3.3 Risk Summary Matrix

| ID | Risk | Severity | Likelihood | Primary Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| R1 | No Service Worker/offline PWA over LAN HTTP | High | Certain | HTTPS LAN server with iOS-trusted CA; split Slice 4 gates |
| R2 | 100 MB weight persistence / RAM peak / eviction | High | Medium | Streamed single-copy load, pre-sized Wasm memory, on-device persistence test, re-fetch fallback |
| R3 | Non-MVP Wasm instructions unsupported on iOS 12 | High | Medium | Strict MVP compile flags, binary feature audit, no libc assumptions |
| R4 | Missing clang/lld/wabt on host | Medium | Certain | Install `clang lld wabt` before Slice 3; keep Slice 1 stdlib-only |
| R5 | Mixed Q4_K/Q6_K types and block padding | Medium | High | Inspect GGUF in Slice 1; support actual types or start with Q4_0 |
| R6 | No-libm math / parity drift | Medium | Medium | Scalar approximations + float32 reference parity test |
| R7 | Tokenizer parity / iOS 12 JS syntax | Medium | Medium | GGUF-extracted BPE, ES2017-only code, no lookbehind |
| R8 | Slow tokens / blocked main thread | Medium | High | Yield between tokens, UI progress/cancel, document expected latency |
| R9 | ABI/memory layout ambiguities | Low–Med | Medium | Fixed memory layout, manifest in config, JS-side sampling |
| R10 | Large binary accidentally committed | Low–Med | Medium | `.gitignore` for GGUF/`pocket.bin`; commit only source/docs |

---

## 4. What I Have to Do

My role is to implement the project slice by slice, exactly as specified in `AGENTS.md`, without skipping gates or jumping ahead to later slices before the current gate passes. I will not modify `pocket.c` or `web/` during Slice 1.

### 4.0 Pre-Flight (Immediate, small)

1. **Commit the documentation baseline.** Add a `.gitignore` for `*.gguf`, `web/pocket.bin`, and local build/test artifacts, then commit `AGENTS.md` and `git-setup-sync-status.md` to `main` and push to `origin` per `git-setup-sync-status.md`.
2. **Download the source GGUF** from the chosen Hugging Face repository into an ignored local directory (e.g., `models/SmolLM2-135M-Instruct-Q4_K_M.gguf`, ~105.5 MB) and verify its checksum/size.
3. **Confirm toolchain install plan.** Defer installation until before Slice 3 unless needed earlier; planned Arch packages: `clang`, `lld`, `wabt`. No Python packages needed for Slice 1.

### 4.1 Slice 1 — Model Verification & Packer (`scripts/pack_gguf.py`)

**Objective:** Parse a `SmolLM2-135M-Instruct` GGUF file with Python's standard library only and produce all artifacts needed by later slices.

**Work items:**

1. Implement a minimal GGUF reader:
   - Header (`magic`, version, tensor count, metadata KV count)
   - Metadata KVs (all GGML types, including strings and arrays)
   - Tensor info table (name, dimensions, GGML type, offset)
   - Alignment and data-section offset
   - `general.alignment` handling
2. Print and verify:
   - Exact architecture hyperparameters: `block_count`, `embedding_length`, `attention.head_count`, `attention.head_count_kv`, `feed_forward_length`, `context_length`, `rope.freq_base`, `attention.layer_norm_rms_epsilon`, `vocab_size`, `tokenizer.ggml.model`, `tokenizer.ggml.bos_token_id`/`eos_token_id`, chat template, tied-embedding status.
   - Every tensor: name, shape, GGML type, byte offset, byte size, and quantization type distribution summary.
3. Extract tokenizer from GGUF metadata:
   - `tokenizer.ggml.tokens` (vocab)
   - `tokenizer.ggml.merges`
   - `tokenizer.ggml.token_type`
   - `tokenizer.ggml.special_tokens` / ChatML markers
   - Write compact `web/tokenizer.json` (or artifact directory matching the final layout).
4. Write `config.json` with architecture hyperparameters plus a tensor manifest: name, offset in `pocket.bin`, byte length, shape, quantization type, and row/block counts.
5. Write `pocket.bin`:
   - Flat, aligned concatenation of quantized tensor payloads only, in a deterministic order.
   - Preserve raw quantized blocks; do not decode or expand weights.
   - Align tensor regions (e.g., 32-byte alignment) and record absolute offsets in the manifest.
   - Pad/handle rows according to GGUF block layout so C kernels can index rows correctly.
   - Emit SHA-256 checksums and total byte counts in the output summary.
6. Add a verification subcommand that re-reads `pocket.bin` + `config.json` and confirms each tensor's byte span matches the source GGUF.

**Gate (must pass before Slice 2):**

- Exact `n_layers`, `dim`, `n_heads`, `n_kv_heads`, `hidden_dim`, `vocab_size` confirmed and printed.
- `pocket.bin` size and SHA-256 reported; all tensor offsets are aligned and within bounds.
- Every GGUF tensor is accounted for exactly once in the manifest.
- Tokenizer serializes/deserializes cleanly and round-trips a sample prompt.
- Script runs with `python3` and no third-party packages.

**Estimated effort:** 1–2 hours.

### 4.2 Slice 2 — Native Scalar C Engine & Parity Harness (`src/pocket.c`, `src/test_native.c`)

**Objective:** Implement the scalar transformer forward pass in portable C and validate it natively with sanitizers and a deterministic reference before compiling to Wasm.

**Work items:**

1. Define shared architecture constants/layout derived from `config.json` (can be passed at init or generated as a header).
2. Implement kernels:
   - Embedding lookup (dequantizing token row on demand)
   - RMSNorm
   - RoPE (scalar sin/cos approximations)
   - Grouped-query attention with KV cache
   - SwiGLU MLP
   - Q4_K dot product (and Q6_K if present in the chosen GGUF; alternatively use `Q4_0` if that route is chosen)
   - Output projection / logits
3. Implement the five exported ABI functions exactly as specified, plus strict bounds checks and error return codes.
4. Implement scalar math helpers with no libm dependency for the Wasm target; keep a build switch so the native build can compare against libm where useful.
5. Build `test_native.c`:
   - Loads `pocket.bin` + `config.json`-derived layout
   - Reads `pocket.bin` into memory and runs greedy generation
   - Prints token IDs, decoded text, per-token timing, and checks logits for NaN/Inf
6. Run sanitizer builds: `gcc -O2 -fsanitize=address,undefined ... -lm`.
7. Parity checks:
   - Deterministic greedy 16-token smoke tests on `"2 + 2 ="` and `"What happens when water reaches 100 C?"`.
   - Compare against a reference implementation (llama.cpp greedy output if available on the host, or a small float32 reference written in Python for a short sequence) and document any discrepancy.
   - Confirm KV cache reset produces identical results across runs.

**Gate (must pass before Slice 3):**

- Zero AddressSanitizer/UndefinedBehaviorSanitizer errors.
- Zero NaN/Inf logits across all layers for the test prompts.
- Greedy output is coherent and matches the reference within expected numerical tolerance (or token-for-token where feasible).
- Native token timing recorded as a baseline.

**Estimated effort:** 4–8 hours (the core engineering slice).

### 4.3 Slice 3 — Scalar Wasm Build (`web/pocket.wasm`)

**Objective:** Compile `src/pocket.c` to a minimal MVP-compatible `wasm32` module and verify its interface and feature set.

**Work items:**

1. Install/verify `clang`, `lld` (`wasm-ld`), and `wabt`.
2. Add `build.sh` with the specified compile command (`clang --target=wasm32 -O2 -nostdlib -Wl,--no-entry -Wl,--export-all ...`) plus the needed memory/linker flags for a fixed linear memory and stack, and explicit exports for the five API functions and `memory`.
3. Avoid/verify against all post-MVP Wasm features (no SIMD, atomics, bulk memory, sign-extension, non-trapping conversions, reference types, multi-value).
4. Provide any required compiler-rt helpers (`memcpy`, `memset`, 64-bit division if emitted) without pulling in libc.
5. Verify exported symbols and signatures match the ABI contract exactly; validate the binary with `wasm-objdump`/`wasm-validate`.
6. Smoke-test instantiation and the ABI in a minimal JS harness (can be run later in a browser).

**Gate (must pass before Slice 4):**

- `web/pocket.wasm` builds reproducibly from `build.sh`.
- All five ABI functions plus `memory` are exported with expected signatures.
- Binary feature audit shows no instructions beyond Wasm MVP.
- Module size is small (target: tens of KB, well under 1 MB) and contains no embedded weights.

**Estimated effort:** 1–2 hours plus toolchain installation.

### 4.4 Slice 4 — Minimal PWA (`web/`)

**Objective:** Build the zero-dependency PWA shell, tokenizer, Wasm loader, async generation loop, and chat UI; validate on the iPhone 6.

**Work items:**

1. Write `web/index.html` with a minimal mobile-first chat UI, status/progress area, prompt input, send/stop controls, output area, and iOS home-screen meta tags (`apple-mobile-web-app-capable`, status bar style, icon).
2. Write `web/manifest.json` with `"display": "standalone"`, name, icons, and start URL.
3. Implement `web/app.js` in ES2017-compatible JavaScript:
   - BPE tokenizer matching Slice 1 tokenizer tests
   - ChatML prompt framing and special-token handling
   - Fetch `pocket.wasm` and instantiate
   - Fetch `config.json` and tokenizer data
   - Stream `pocket.bin` directly into pre-allocated Wasm memory via `ReadableStream` reader with progress
   - Call `pocket_get_weights_buf`, `pocket_init`, then per-token `pocket_eval_token` loop yielding via `setTimeout(0)` between tokens
   - Read logits view and perform greedy/temperature/top-k sampling in JS
   - Decode generated token IDs to text incrementally and support cancellation
   - Display clear errors (load failure, memory failure, HTTP status) without unhandled promise rejections
4. Write `web/sw.js` to cache the app shell and Model assets strategy (with cache-versioning and cleanup). Accept that offline weight caching needs on-device verification.
5. Serve on LAN for functional testing (plain HTTP) and separately set up HTTPS + trusted local CA for PWA/offline testing.
6. On-device gate on iPhone 6 / iOS 12.5.8 Safari:
   - Page loads; `pocket.wasm` instantiates with no WebKit errors.
   - Weights stream into Wasm memory with expected byte count and no jetsam/tab reload.
   - A 16-token prompt completes and produces coherent text.
   - Measure per-token latency and peak memory behavior; record results.
   - Over HTTPS: Share → Add to Home Screen, launch standalone, airplane-mode reload; verify whether `pocket.bin` persists offline without eviction.

**Gate (must pass to call the project functional):**

- All four Slice 4 checklist items pass on the physical iPhone 6.
- If offline persistence fails due to iOS storage policy, document the failure with evidence and implement the fallback (re-fetch from LAN server on cold start) while keeping offline shell caching.

**Estimated effort:** 2–4 hours plus iterative device testing.

### 4.5 Post-Gate Follow-Ups (Only After Core Pipeline Works)

- Record measured latency and memory numbers in a short on-device test report.
- Add sampling controls (temperature, top-k) in the UI.
- Decide whether to support both `Q4_0` and `Q4_K_M` GGUF inputs.
- Evaluate the optional `one-million-params` smoke test if an isolated Wasm pipeline sanity check is still useful (not required once Slice 3/4 pass).
- Update `AGENTS.md` status notes or add run instructions once the build works.

---

## 5. Open Decisions for Confirmation

These are small decisions that affect the build; sensible defaults are proposed for each:

1. **Quantization for the first end-to-end build.** Default: use `Q4_K_M` as specified, inspect its actual types in Slice 1, and add a `Q4_0` fallback only if kernel complexity risks the schedule.
2. **Sampling location.** Default: sampling in JavaScript over the exported logits buffer; C computes forward pass only. This resolves the kernel-list/ABI mismatch.
3. **HTTPS for iOS PWA test.** Default: test inference over HTTP first, then set up an HTTPS LAN server with a locally trusted certificate for Service Worker/offline testing. This requires installing a CA profile on the iPhone.
4. **Model artifact storage.** Default: keep GGUF and `pocket.bin` untracked and local; never commit them to GitHub.
5. **Toolchain installation.** Default: install `clang`, `lld`, and `wabt` via the system package manager before Slice 3.

---

## 6. Immediate Next Actions

1. Add `.gitignore` and make the initial commit/push of `AGENTS.md`, `git-setup-sync-status.md`, and this report.
2. Download `SmolLM2-135M-Instruct-Q4_K_M.gguf` (~105.5 MB) into an ignored `models/` directory and check its SHA-256.
3. Write and run `scripts/pack_gguf.py` (Slice 1) to inspect tensors and emit `config.json`, `tokenizer.json`, `pocket.bin`.
4. Report Slice 1 gate results (hyperparameters, quant-type distribution, artifact sizes, checksums) before writing any `src/pocket.c` or `web/` files.

**Current status:** Slice 1 not started. Documentation and Git configuration reviewed; host toolchain and model availability assessed.
