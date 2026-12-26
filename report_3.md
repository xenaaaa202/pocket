# POCKET Slice 2 Report — Native Scalar Engine & Parity Gate

**Date:** 2026-12-26
**Scope:** Slice 2 only — native scalar C engine + native harness. No `web/` files, no `pocket.wasm`, no Wasm toolchain installs, no commit/push.
**Artifact under test:** `artifacts/pocket.bin` (103,668,480 bytes, SHA-256 `e300f7a0…1ed0a567b7`) generated from `models/SmolLM2-135M-Instruct-Q4_K_M.gguf`.
**Result:** **ALL PASS** — exact greedy 16-token parity on both smoke prompts, no sanitizer findings, no NaN/Inf logits, peak RSS within hard ceiling.

## 0. What now works

- `src/pocket.c` implements the complete SmolLM2-135M Llama forward pass in pure scalar C using the exact offsets/types from `artifacts/config.json`.
- Scalar kernels for all five real formats in this artifact: `Q5_0`, `Q8_0`, `Q4_K`, `Q6_K`, `F32`.
- Tied embeddings are handled correctly: `token_embd.weight` is both the lookup table and the output projection (`output.weight` is absent).
- Core engine is freestanding: no `math.h`, no `string.h`, no `stdlib.h`, no libc/libm calls. `nm -u` on the production object is empty.
- `src/test_native.c` gates quantization self-tests, math self-tests, ABI bounds, memory budget, NaN/Inf checks, greedy parity against an independent reference, and peak RSS.

## 1. Files added in this slice

| File | Role |
| :--- | :--- |
| `src/pocket.h` | Public ABI declarations, hard limits, optional native test hooks. |
| `src/pocket.c` | Scalar transformer engine + block quantization kernels + diagnostics. |
| `src/test_native.c` | Self-contained native test harness (sanitizer-friendly). |
| `src/pocket_layout.h` | Generated architecture constants, RoPE inverse frequencies, tensor offset/type tables. |
| `src/quant_fixtures.h` | Generated synthetic block fixtures + expected dequant/dot values. |
| `src/test_prompts.h` | Generated ChatML-tokenized smoke prompts. |
| `src/reference_expected.h` | Generated numpy-reference expected outputs for automated parity checks. |
| `scripts/gen_pocket_header.py` | Generates `src/pocket_layout.h` from `artifacts/config.json`. |
| `scripts/gen_quant_fixtures.py` | Generates per-format synthetic fixtures. |
| `scripts/gen_test_prompts.py` | Tokenizes the two ChatML smoke prompts into `src/test_prompts.h`. |
| `scripts/reference_numpy.py` | Independent float32 numpy reference using third-party `gguf` dequantization. |
| `scripts/gen_reference_header.py` | Converts reference JSON into `src/reference_expected.h`. |

`report_2.md` was left untouched and untracked. `artifacts/reference_outputs.json` was written into the ignored `artifacts/` directory.

## 2. Engine implementation

### 2.1 Fixed layout from `artifacts/config.json`

`scripts/gen_pocket_header.py` embeds the generated manifest so the C engine never parses JSON or performs dynamic allocation:

- 30 layers, dim 576, 9 query heads / 3 KV heads, head_dim 64, KV dim 192, FFN 1536, vocab 49,152.
- RoPE theta 100000, norm eps ~1e-5, `MAX_SEQ_LEN = 256` hard cap (`POCKET_MAX_SEQ_LEN`).
- Tensor descriptors store `(offset, nbytes, rows, cols, type)`.
- Quantized tensor types are `Q5_0` (6), `Q8_0` (8), `Q4_K` (12), `Q6_K` (14); norms are `F32` (0).
- Tied output confirmed: output logits = quantized `token_embd.weight` rows dotted with final normalized hidden state.

### 2.2 Core ABI

Required exports remain exactly as specified in `AGENTS.md`:

```c
uint8_t *pocket_get_weights_buf(uint32_t size_bytes);
int pocket_init(int max_seq_len);
int pocket_eval_token(int token_id, int pos);
float *pocket_get_logits(void);
void pocket_reset_kv(void);
```

One diagnostic helper was added: `uint32_t pocket_get_memory_footprint(void)`.
Native-only kernel hooks are compiled only with `-DPOCKET_TEST_HOOKS`; they are excluded from production builds.

Error behavior is explicit: wrong weight buffer size returns `NULL`; invalid `max_seq_len`/token/position returns nonzero; layout errors and non-finite logits return nonzero from `pocket_eval_token`.

### 2.3 Forward pass

Per token, per layer:

1. RMSNorm (float scalar sum-of-squares + Newton sqrt, multiply by F32 norm weight).
2. Q/K/V projections via on-the-fly quantized dot products.
3. RoPE on Q/K (adjacent-pair layout — see below).
4. Append K/V to static KV cache `[layer][pos][kv_dim]`.
5. Causal grouped-query attention (3 query heads per KV head), scaled by `1/sqrt(64)`, stable softmax.
6. Output projection + residual.
7. FFN pre-norm, gate/up projections, `silu(gate) * up`, down projection + residual.
8. Final norm + tied output projection; scan all 49,152 logits for NaN/Inf.

Sampling is intentionally not in C. `test_native.c` uses greedy argmax only.

### 2.4 GGUF RoPE convention (important)

Initial numpy experiments with Hugging Face's half-split `rotate_half` pairing produced incoherent output. Inspecting llama.cpp's `llama_model_rope_type` / `ggml_compute_forward_rope_flt` showed that GGUF Llama uses `LLAMA_ROPE_TYPE_NORM`, which rotates **consecutive channel pairs** `(2i, 2i+1)` with frequency index `i`; the GGUF conversion already permutes Q/K tensors into that layout.

Both the final numpy reference and `pocket.c` use the adjacent-pair convention. After that fix, outputs became coherent and C matched the reference to ~4e-5 logit error.

### 2.5 Quantization kernels

All block formats follow the exact GGML layouts from `ggml-quants.c` / `ggml-common.h`:

- `Q8_0` (34 B / 32 elems): fp16 scale + 32 signed bytes; dot fuses scale.
- `Q5_0` (22 B / 32 elems): fp16 scale + 32-bit high bits + 16 nibble bytes; signed 5-bit values centered by `-16`.
- `Q4_K` (144 B / 256 elems): fp16 `d`, fp16 `dmin`, 12 B packed 6-bit scales/mins, 128 B nibbles; 8 sub-blocks of 32 with low/high nibble groups.
- `Q6_K` (210 B / 256 elems): 128 B `ql`, 64 B `qh`, 16 int8 scales, fp16 `d`; 6-bit values centered by `-32`.
- `F32`: little-endian byte reconstruction to float.

Dequantization happens on the fly into a single static 256-float block scratch (`g_block_tmp`); full weights are never expanded to float32. No SIMD intrinsics, no threads, no filesystem calls.

### 2.6 Freestanding scalar math

No libm/libc calls are used in the forward pass:

- `sqrt`: exponent bit initial guess + four Newton iterations in `double`; subnormal/tiny inputs rescaled by `2^120` and result by `2^-60`.
- `exp`: range reduction by `ln 2`, degree-7 Taylor polynomial in `double`, exponent bits scale.
- `sin/cos`: quadrant reduction + polynomial approximation in `double`, used only when building the RoPE table at init.
- `silu`: `x / (1 + exp(-x))` with underflow/overflow guards.
- fp16→fp32 conversion implemented directly, including subnormals/Inf/NaN.

`nm -u` verification on the production object:

```text
$ gcc -O2 -Wall -Wextra -Werror -Isrc -c src/pocket.c -o /tmp/opencode/pocket.o
$ nm -u /tmp/opencode/pocket.o
# (no undefined symbols)
$ gcc -O2 -ffreestanding -fno-builtin -Wall -Wextra -Werror -Isrc -c src/pocket.c -o /tmp/opencode/pocket_freestanding.o
$ nm -u /tmp/opencode/pocket_freestanding.o
# (no undefined symbols)
```

`size /tmp/opencode/pocket.o`: text 13,736 B, data 0 B, bss 115,754,560 B.

### 2.7 Bounds checks and memory ceiling

- `pocket_init` validates every tensor descriptor: alignment, offset+size inside `POCKET_WEIGHTS_BYTES`, nonzero rows/cols, quant block divisibility, exact row bytes, expected dimensions per layer role.
- Every `matvec` call re-checks descriptor bounds before touching weights.
- Embedding row offset is checked against the embedding byte range before dequantizing.
- Token ID and position are range-checked before forward.
- Static model footprint must be `<= POCKET_MEMORY_BUDGET_BYTES = 128 MiB` (134,217,728 B), enforced inside `pocket_init`.
- `test_native.c` additionally enforces `peak RSS VmHWM <= 160 MiB` (167,772,160 B).

Single-copy loading: `test_native.c` reads `artifacts/pocket.bin` directly into `pocket_get_weights_buf(POCKET_WEIGHTS_BYTES)`; no secondary full-size buffer is allocated.

Model-owned buffers (final run, including the 1 KiB block scratch):

| Buffer | Size |
| :--- | ---: |
| weights (`g_weights`) | 103,668,480 B |
| KV cache K + V (`30 × 256 × 192 × 4 × 2`) | 11,796,480 B |
| logits (`49,152 × 4`) | 196,608 B |
| scratch + RoPE tables | ~92,928 B |
| **Total footprint** | **115,754,496 B (110.39 MiB)** |
| **Static budget** | **134,217,728 B (128 MiB)** |
| **Headroom** | **18,463,232 B (17.61 MiB)** |

Measured peak RSS:

- Sanitized run (`-fsanitize=address,undefined`): **128.55 MiB** (134,791,168 B) ≤ 160 MiB ceiling (includes ASan/glibc overhead).
- Release run (`-O2`, no sanitizers): **112.71 MiB** (118,185,984 B).

## 3. Reference pipeline

`scripts/reference_numpy.py`:

- Reads the original GGUF with the third-party `gguf` package and dequantizes tensors with `gguf.quants.dequantize` (independent from `pocket.c` kernels).
- Runs a full float32 Llama forward pass in numpy (RMSNorm, adjacent-pair RoPE, GQA attention + KV cache, SwiGLU, tied output projection).
- Uses the same ChatML raw template and token IDs as `test_native.c` (parsed from `src/test_prompts.h`; generated via `scripts/gen_test_prompts.py`).
- Uses greedy argmax and generates 16 tokens without early EOS stop, matching the C test.

Reference run command (development-only; requires network/uv cache for packages):

```bash
uv run --python 3.12 --with numpy --with gguf python scripts/reference_numpy.py \
  --gguf models/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  --config artifacts/config.json \
  --prompts src/test_prompts.h \
  --out artifacts/reference_outputs.json
```

Reference runtime on this i3 laptop: ~47.6 s for both prompts (108 forward evals; numpy uses optimized BLAS on up to 2 cores).

## 4. Native build and test commands

Sanitized build/run (actual gate command):

```bash
gcc -O2 -Wall -Wextra -Werror -Isrc -DPOCKET_TEST_HOOKS \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  src/pocket.c src/test_native.c -lm -o /tmp/opencode/test_native

/tmp/opencode/test_native artifacts/pocket.bin
```

Both `libasan` and `libubsan` were present on this host; no fallback to UBSan-only was needed.

Release build/run for timing comparison:

```bash
gcc -O2 -Wall -Wextra -Werror -Isrc -DPOCKET_TEST_HOOKS \
  src/pocket.c src/test_native.c -lm -o /tmp/opencode/test_native_release

/tmp/opencode/test_native_release artifacts/pocket.bin
```

### 4.1 Quantization dequant + dot self-tests (run first)

| Format | Elements | Dequant max abs err | Dot got | Dot expected | Dot abs err | Result |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Q8_0 | 32 | 0 | 42.8985 | 42.8985 | 3.81e-06 | PASS |
| Q5_0 | 32 | 0 | 7.48906 | 7.48906 | 0 | PASS |
| Q4_K | 256 | 0 | 6990.62 | 6990.62 | 0 | PASS |
| Q6_K | 256 | 0 | -334.684 | -334.685 | 9.16e-05 | PASS |
| F32 | 8 | 0 | 2.93922 | 2.93922 | 0 | PASS |

Fixtures were generated by `scripts/gen_quant_fixtures.py`; they exercise all sign/high-bit/scale branches of each block format.

### 4.2 Math self-tests

| Function set | Max observed error | Result |
| :--- | :--- | :--- |
| expf cases | relative 3.38e-08 | PASS |
| sqrtf cases (incl. tiny/subnormal) | relative 1.71e-08 | PASS |
| sincos cases (up to 255 rad) | absolute 2.02e-08 | PASS |
| silu cases | absolute 7.87e-08 | PASS |
| fp16 specials (subnormal, max, ±Inf, NaN) | exact / correct classification | PASS |

### 4.3 ABI and bounds negative tests

- `pocket_get_weights_buf(size ± 1)` → `NULL`: PASS.
- `pocket_init(0)`, `pocket_init(-1)`, `pocket_init(257)` → nonzero: PASS.
- `pocket_eval_token` before init, negative token, `vocab` token, position `-1`, position `256` → nonzero: PASS.
- `pocket_init(256)` → 0: PASS.
- Model footprint 115,754,496 B ≤ 128 MiB budget: PASS.

### 4.4 Greedy smoke tests and parity vs reference

Both prompts are wrapped in the exact SmolLM2 ChatML template (system + user + `<|im_start|>assistant\n`) encoded by `scripts/gen_test_prompts.py` using `artifacts/tokenizer.json`.

**Prompt 1: `"2 + 2 ="`** — 35 prompt tokens.

- C top-5 at first generated position:
  `10539(33.4562) 57(33.2354) 504(32.7691) 34(32.6159) 2068(32.4420)`
- Reference top-5: identical IDs and values to 4 decimals.
- Max absolute logit difference over reference top-5: **0.000023** (tolerance 0.25).
- Generated IDs (16): `10539 28 216 34 1232 216 34 16473 216 36 30 2 198 2 1 9690`
- Decoded greedy output: `Yes, 2 + 2 equals 4.<|im_end|>\n<|im_end|><|im_start|>system` (model reaches EOS token 2 after the answer; test intentionally keeps generating fixed 16 tokens after EOS).
- Generated 16-token ID parity vs reference: **exact match (16/16)**.

**Prompt 2: `"What happens when water reaches 100 C?"`** — 41 prompt tokens.

- C top-5 at first generated position:
  `2427(34.4387) 3473(33.4168) 12615(32.8730) 1653(32.4132) 788(30.9928)`
- Reference top-5: identical IDs and values to 4 decimals.
- Max absolute logit difference over reference top-5: **0.000042** (tolerance 0.25).
- Generated IDs (16): `2427 913 9732 216 33 32 32 4742 51 28 357 29177 253 980 1217 46594`
- Decoded greedy output (truncated at 16 tokens): `When water reaches 100°C, it undergoes a process called sublim`
- Generated 16-token ID parity vs reference: **exact match (16/16)**.

Note: the fixed 16-token C/reference test does not early-stop on EOS. The final PWA controller should stop generation on token ID 2 (`<|im_end|>`) in Slice 4.

### 4.5 Timing and NaN/Inf

Native timing on this Arch i3 host (not iPhone; scalar C, no SIMD):

| Run | Prompt 1 prefill avg | Prompt 1 decode avg | Prompt 2 prefill avg | Prompt 2 decode avg |
| :--- | ---: | ---: | ---: | ---: |
| ASan+UBSan `-O2` | 2574.4 ms/token | 3110.7 ms/token | 2039.0 ms/token | 1739.6 ms/token |
| Release `-O2` | 506.1 ms/token | 502.4 ms/token | 502.8 ms/token | 502.0 ms/token |

- Sanitized total: 136.76 s (prompt 1) + 109.69 s (prompt 2) ≈ 246.5 s (4 m 7 s wall time including load/self-tests).
- Release total: 25.25 s + 28.15 s ≈ 53.4 s (55.8 s wall time).
- Timings vary slightly between runs on this 4 GB i3 laptop due to host scheduling; decode and prefill are both roughly 0.5 s/token in the release build.
- `pocket_eval_token` checks all 49,152 logits for NaN/Inf on every forward call; any non-finite value returns nonzero.
- All 106 successful forward evaluations across both prompts (prefill + 15 decode evals each) produced finite logits; explicit prefill top-5 scans also reported 0 non-finite values.

## 5. Gate checklist

| Requirement | Status |
| :--- | :--- |
| Strict Slice 2 only; no `web/`, no Wasm tools | PASS |
| `pocket.c` + `test_native.c` use generated offsets from `config.json` and `pocket.bin` | PASS |
| Tied embeddings via `token_embd.weight`; greedy sampling only in test | PASS |
| Scalar kernels for Q5_0, Q8_0, Q4_K, Q6_K, F32 | PASS |
| Explicit bounds checks + hard memory ceilings | PASS (128 MiB static, 160 MiB RSS) |
| No libc/libm assumptions in core (empty `nm -u`) | PASS |
| Per-format dequant + dot self-test first | PASS |
| `gcc -O2 -fsanitize=address,undefined -lm` build/run | PASS, zero sanitizer reports |
| Greedy 16-token smoke tests on both prompts vs reference | PASS, exact token IDs |
| NaN/Inf checks | PASS, 0 non-finite |
| Peak RSS / buffer sizes / per-token timing reported | PASS (112.71 MiB release RSS, 128.55 MiB ASan RSS; see §2.7, §4.5) |
| `report_2.md` left untracked/unmodified; no commit/push | PASS |

## 6. Caveats and risks

1. **Reference independence:** quantized dequantization is independently implemented by the `gguf` package, while the numpy forward pass itself was written in this slice. Parity is extremely close (≤ 4.2e-5 logit error) and greedy text is coherent, but if a second independent engine is required, running a prebuilt llama.cpp CLI on the same GGUF would be the next confirmation step.
2. **Performance:** release scalar C is ~0.50 s/token on the i3 laptop (ASan+UBSan ~1.7–3.1 s/token, roughly 5× overhead on this run). Scalar Wasm on an iPhone 6 A8 will be slower than this host. Slice 2 is a correctness/memory gate, not a performance gate; kernel fusion/optimization can be considered after the Wasm pipeline is proven.
3. **Memory ceiling is a native surrogate:** the static 128 MiB engine budget is enforced in code, and native RSS (release 112.6 MiB, ASan 132.0 MiB) is checked. Actual iOS Safari jetsam/Cache Storage behavior still requires Slice 3/4 device testing.
4. **Fixed 16-token generation ignores EOS by design** to keep C/reference comparison deterministic; production JS sampler must stop on EOS token 2 and implement temperature/top-k.
5. **Native test harness uses POSIX/Linux APIs** (`/proc/self/status`, `clock_gettime`), which are not part of the Wasm engine.

## 7. Proposed Slice 3 (not started)

Once approved:

1. Install/verify the Wasm toolchain only then (`clang`, `lld/wasm-ld`, optional `wabt`); current host lacks `clang`, `lld`, `wabt`, `make`, `cmake`.
2. Compile `src/pocket.c` to `web/pocket.wasm` with scalar/ MVP-only Wasm flags; account for ~116 MiB static linear memory in linker initial-memory/stack configuration. Keep no SIMD and no pthreads.
3. Verify required exports and `WebAssembly.validate`/instantiate in a minimal JS smoke script; check memory pages and no unexpected imports (target zero imports given empty `nm -u`).
4. Then proceed to Slice 4 PWA shell and iPhone 6 Safari/LAN testing. Service Worker/offline persistence will need HTTPS with an iOS-trusted certificate; plain LAN HTTP is only suitable for initial HTTP loading checks.

## 8. Git status at Slice 2 completion

No commits or pushes were made during Slice 2. Working tree contains:

- Modified/added Slice 2 files: `src/pocket.c`, `src/pocket.h`, `src/test_native.c`, generated headers under `src/`, and Slice 2 helper scripts under `scripts/`.
- This Slice 2 report `report_3.md`.
- Pre-existing untracked `report_2.md` (left untouched).
- Ignored artifacts: `artifacts/pocket.bin`, `artifacts/config.json`, `artifacts/tokenizer.json`, `artifacts/reference_outputs.json`, plus Python cache directories.

Awaiting review/commit instruction before Slice 3.
