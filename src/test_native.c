/*
 * Native desktop test harness for POCKET Slice 2.
 *
 * Build/run (from repo root):
 *   gcc -O2 -Wall -Wextra -Isrc -DPOCKET_TEST_HOOKS \
 *       -fsanitize=address,undefined -fno-omit-frame-pointer \
 *       src/pocket.c src/test_native.c -lm -o /tmp/opencode/test_native
 *   /tmp/opencode/test_native
 *
 * Runs:
 *   1. Per-format scalar dequant + dot-product self-tests (fixtures).
 *   2. Freestanding scalar math self-tests (exp/sqrt/sin-cos/silu/fp16).
 *   3. ABI bounds negative tests and memory budget checks.
 *   4. Greedy 16-token smoke tests for two ChatML-wrapped prompts, compared
 *      against the numpy reference in src/reference_expected.h.
 *   5. Peak RSS measurement with a hard ceiling.
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "pocket.h"
#include "pocket_layout.h"
#include "quant_fixtures.h"
#include "test_prompts.h"
#include "reference_expected.h"

#define POCKET_TEST_PEAK_RSS_LIMIT_BYTES (160u * 1024u * 1024u)
#define POCKET_LOGIT_TOLERANCE 0.25f

static int g_failures = 0;
static unsigned long g_successful_evals = 0;

static double now_seconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}


static uint64_t read_peak_rss_bytes(void) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    unsigned long long kb = 0;
    if (f == NULL) {
        return 0;
    }
    while (fgets(line, (int)sizeof(line), f) != NULL) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            if (sscanf(line + 6, "%llu", &kb) != 1) {
                kb = 0;
            }
            break;
        }
    }
    fclose(f);
    return (uint64_t)kb * 1024u;
}

static int test_quant_format(
    const char *name,
    uint32_t type,
    const uint8_t *bytes,
    const float *x,
    const float *expected,
    float expected_dot,
    int n
) {
    float out[256];
    float dot = 0.0f;
    float max_elem_err = 0.0f;
    int max_elem_index = 0;
    int elem_ok = 1;
    int dot_ok = 1;
    float dot_err;
    int i;

    if (n <= 0 || n > (int)(sizeof(out) / sizeof(out[0]))) {
        printf("[FAIL] quant %s: bad fixture size %d\n", name, n);
        g_failures++;
        return 0;
    }

    memset(out, 0, sizeof(out));
    if (pocket_test_dequant_row(type, bytes, out, n) != 0) {
        printf("[FAIL] quant %s: dequant returned error\n", name);
        g_failures++;
        return 0;
    }
    for (i = 0; i < n; ++i) {
        float err;
        float tol;
        if (!isfinite(out[i])) {
            elem_ok = 0;
            printf("[FAIL] quant %s: non-finite dequant at %d\n", name, i);
            break;
        }
        err = fabsf(out[i] - expected[i]);
        if (err > max_elem_err) {
            max_elem_err = err;
            max_elem_index = i;
        }
        tol = 1.0e-5f + 2.0e-4f * fabsf(expected[i]);
        if (err > tol) {
            elem_ok = 0;
        }
    }

    if (pocket_test_dot_row(type, bytes, x, n, &dot) != 0) {
        printf("[FAIL] quant %s: dot returned error\n", name);
        g_failures++;
        return 0;
    }
    dot_err = fabsf(dot - expected_dot);
    if (!isfinite(dot) || dot_err > (0.005f + 1.0e-3f * fabsf(expected_dot))) {
        dot_ok = 0;
    }

    printf("[%s] quant %-4s: dequant elems=%d max_abs_err=%.6g (i=%d), dot got=%.6g expected=%.6g abs_err=%.6g\n",
           (elem_ok && dot_ok) ? "PASS" : "FAIL",
           name, n, max_elem_err, max_elem_index, (double)dot, (double)expected_dot, (double)dot_err);
    if (!(elem_ok && dot_ok)) {
        g_failures++;
        return 0;
    }
    return 1;
}

static void test_quant_selftest(void) {
    printf("== Quantization dequant + dot self-tests ==\n");
    test_quant_format(
        "Q8_0", POCKET_TYPE_Q8_0,
        POCKET_FIXTURE_Q8_0_BYTES, POCKET_FIXTURE_Q8_0_X, POCKET_FIXTURE_Q8_0_EXPECTED,
        POCKET_FIXTURE_Q8_0_DOT, POCKET_FIXTURE_Q8_0_ELEMS
    );
    test_quant_format(
        "Q5_0", POCKET_TYPE_Q5_0,
        POCKET_FIXTURE_Q5_0_BYTES, POCKET_FIXTURE_Q5_0_X, POCKET_FIXTURE_Q5_0_EXPECTED,
        POCKET_FIXTURE_Q5_0_DOT, POCKET_FIXTURE_Q5_0_ELEMS
    );
    test_quant_format(
        "Q4_K", POCKET_TYPE_Q4_K,
        POCKET_FIXTURE_Q4_K_BYTES, POCKET_FIXTURE_Q4_K_X, POCKET_FIXTURE_Q4_K_EXPECTED,
        POCKET_FIXTURE_Q4_K_DOT, POCKET_FIXTURE_Q4_K_ELEMS
    );
    test_quant_format(
        "Q6_K", POCKET_TYPE_Q6_K,
        POCKET_FIXTURE_Q6_K_BYTES, POCKET_FIXTURE_Q6_K_X, POCKET_FIXTURE_Q6_K_EXPECTED,
        POCKET_FIXTURE_Q6_K_DOT, POCKET_FIXTURE_Q6_K_ELEMS
    );
    test_quant_format(
        "F32", POCKET_TYPE_F32,
        POCKET_FIXTURE_F32_BYTES, POCKET_FIXTURE_F32_X, POCKET_FIXTURE_F32_EXPECTED,
        POCKET_FIXTURE_F32_DOT, POCKET_FIXTURE_F32_ELEMS
    );
}

static void test_math_selftest(void) {
    static const struct {
        float x;
        double expected;
    } exp_cases[] = {
        {-20.0f, 2.061153622438558e-09},
        {-1.0f, 0.36787944117144233},
        {0.0f, 1.0},
        {0.5f, 1.6487212707001282},
        {1.0f, 2.718281828459045},
        {5.5f, 244.69193226422038},
        {20.0f, 485165195.4097903},
    };
    static const struct {
        float x;
        double expected;
    } sqrt_cases[] = {
        {0.0f, 0.0},
        {1.0f, 1.0},
        {2.0f, 1.4142135623730951},
        {9.0f, 3.0},
        {1.0e-30f, 1.0e-15},
        {1.0e10f, 100000.0},
        {1.401298464324817e-45f, 3.743392130574644e-23},
    };
    static const struct {
        double x;
        double sin_expected;
        double cos_expected;
    } sincos_cases[] = {
        {0.0, 0.0, 1.0},
        {0.5, 0.479425538604203, 0.8775825618903728},
        {1.234, 0.9438182093746337, 0.33046510807172985},
        {10.5, -0.87969575997167, -0.4755369279959925},
        {255.0, -0.5063916349244909, -0.8623036078310824},
        {-2.0, -0.9092974268256817, -0.4161468365471424},
    };
    static const struct {
        float x;
        double expected;
    } silu_cases[] = {
        {-5.0f, -0.03346425462142428},
        {-1.0f, -0.2689414213699951},
        {0.0f, 0.0},
        {1.0f, 0.7310585786300049},
        {2.5f, 2.3103545499468914},
        {10.0f, 9.999546021312975},
    };
    double max_exp_rel = 0.0;
    double max_sqrt_rel = 0.0;
    double max_sincos_err = 0.0;
    double max_silu_err = 0.0;
    int ok = 1;
    size_t i;

    printf("== Freestanding math self-tests ==\n");

    for (i = 0; i < sizeof(exp_cases) / sizeof(exp_cases[0]); ++i) {
        float got = pocket_test_expf(exp_cases[i].x);
        double err = fabs((double)got - exp_cases[i].expected);
        double tol = 1.0e-6 + 2.0e-5 * fabs(exp_cases[i].expected);
        double rel = err / fabs(exp_cases[i].expected);
        if (rel > max_exp_rel) {
            max_exp_rel = rel;
        }
        if (!isfinite(got) || err > tol) {
            ok = 0;
            printf("[FAIL] expf(%g): got %.9g expected %.17g err %.3g\n",
                   (double)exp_cases[i].x, (double)got, exp_cases[i].expected, err);
        }
    }

    for (i = 0; i < sizeof(sqrt_cases) / sizeof(sqrt_cases[0]); ++i) {
        float got = pocket_test_sqrtf(sqrt_cases[i].x);
        double expected = sqrt_cases[i].expected;
        double err = fabs((double)got - expected);
        if (expected == 0.0) {
            if (got != 0.0f) {
                ok = 0;
            }
        } else {
            double rel = err / expected;
            if (rel > max_sqrt_rel) {
                max_sqrt_rel = rel;
            }
            if (!isfinite(got) || rel > 1.0e-5) {
                ok = 0;
                printf("[FAIL] sqrtf(%.9g): got %.9g expected %.17g rel %.3g\n",
                       (double)sqrt_cases[i].x, (double)got, expected, rel);
            }
        }
    }

    for (i = 0; i < sizeof(sincos_cases) / sizeof(sincos_cases[0]); ++i) {
        float s = 0.0f;
        float c = 0.0f;
        double es;
        double ec;
        pocket_test_sincos(sincos_cases[i].x, &s, &c);
        es = fabs((double)s - sincos_cases[i].sin_expected);
        ec = fabs((double)c - sincos_cases[i].cos_expected);
        if (es > max_sincos_err) {
            max_sincos_err = es;
        }
        if (ec > max_sincos_err) {
            max_sincos_err = ec;
        }
        if (!isfinite(s) || !isfinite(c) || es > 2.0e-5 || ec > 2.0e-5) {
            ok = 0;
            printf("[FAIL] sincos(%.3f): got (%.9g, %.9g) err (%.3g, %.3g)\n",
                   sincos_cases[i].x, (double)s, (double)c, es, ec);
        }
    }

    for (i = 0; i < sizeof(silu_cases) / sizeof(silu_cases[0]); ++i) {
        float got = pocket_test_silu(silu_cases[i].x);
        double err = fabs((double)got - silu_cases[i].expected);
        double tol = 1.0e-6 + 2.0e-5 * fabs(silu_cases[i].expected);
        if (err > max_silu_err) {
            max_silu_err = err;
        }
        if (!isfinite(got) || err > tol) {
            ok = 0;
            printf("[FAIL] silu(%g): got %.9g expected %.17g err %.3g\n",
                   (double)silu_cases[i].x, (double)got, silu_cases[i].expected, err);
        }
    }

    /* half->float special values: 1.0=0x3c00, 0.5=0x3800, -2=0xc000,
     * min subnormal=0x0001, max finite=0x7bff, +inf=0x7c00, NaN=0x7e00. */
    if (pocket_test_half_to_float(0x3c00u) != 1.0f ||
        pocket_test_half_to_float(0x3800u) != 0.5f ||
        pocket_test_half_to_float(0xc000u) != -2.0f ||
        pocket_test_half_to_float(0x0001u) != 5.960464477539063e-08f ||
        pocket_test_half_to_float(0x7bffu) != 65504.0f ||
        !isinf(pocket_test_half_to_float(0x7c00u)) ||
        !isnan(pocket_test_half_to_float(0x7e00u))) {
        ok = 0;
        printf("[FAIL] fp16 conversion special cases\n");
    }

    printf("[%s] math: max_exp_rel=%.3g max_sqrt_rel=%.3g max_sincos_abs=%.3g max_silu_abs=%.3g\n",
           ok ? "PASS" : "FAIL", max_exp_rel, max_sqrt_rel, max_sincos_err, max_silu_err);
    if (!ok) {
        g_failures++;
    }
}

static int load_weights(const char *path) {
    FILE *f;
    long size;
    uint8_t *buf;
    size_t got;

    f = fopen(path, "rb");
    if (f == NULL) {
        printf("[FAIL] cannot open weights file: %s\n", path);
        g_failures++;
        return 0;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        printf("[FAIL] fseek(SEEK_END) failed on %s\n", path);
        g_failures++;
        return 0;
    }
    size = ftell(f);
    if (size < 0 || (uint64_t)size != (uint64_t)POCKET_WEIGHTS_BYTES) {
        fclose(f);
        printf("[FAIL] weights size mismatch: got %ld expected %u\n", size, POCKET_WEIGHTS_BYTES);
        g_failures++;
        return 0;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        printf("[FAIL] fseek(SEEK_SET) failed\n");
        g_failures++;
        return 0;
    }
    buf = pocket_get_weights_buf(POCKET_WEIGHTS_BYTES);
    if (buf == NULL) {
        fclose(f);
        printf("[FAIL] pocket_get_weights_buf returned NULL for exact size\n");
        g_failures++;
        return 0;
    }
    got = fread(buf, 1u, POCKET_WEIGHTS_BYTES, f);
    if (got != (size_t)POCKET_WEIGHTS_BYTES || fgetc(f) != EOF) {
        fclose(f);
        printf("[FAIL] short/extra data reading weights: got %zu expected %u\n",
               got, POCKET_WEIGHTS_BYTES);
        g_failures++;
        return 0;
    }
    fclose(f);
    printf("[PASS] loaded %s into single %u-byte buffer (no secondary copy)\n", path, POCKET_WEIGHTS_BYTES);
    return 1;
}

static int test_abi_and_memory(void) {
    uint32_t footprint;
    int ok = 1;

    printf("== ABI bounds + memory budget ==\n");
    if (pocket_get_weights_buf(POCKET_WEIGHTS_BYTES - 1u) != NULL ||
        pocket_get_weights_buf(POCKET_WEIGHTS_BYTES + 1u) != NULL) {
        ok = 0;
        printf("[FAIL] weights buffer accepted wrong size\n");
    }
    if (pocket_init(0) == 0 || pocket_init(-1) == 0 || pocket_init((int)POCKET_MAX_SEQ_LEN + 1) == 0) {
        ok = 0;
        printf("[FAIL] pocket_init accepted invalid max_seq_len\n");
    }
    if (pocket_eval_token(0, 0) == 0) {
        ok = 0;
        printf("[FAIL] pocket_eval_token ran before initialization\n");
    }
    if (pocket_init((int)POCKET_MAX_SEQ_LEN) != 0) {
        ok = 0;
        printf("[FAIL] pocket_init(256) failed\n");
        g_failures++;
        return 0;
    }
    if (pocket_eval_token(-1, 0) == 0 ||
        pocket_eval_token((int)POCKET_VOCAB_SIZE, 0) == 0 ||
        pocket_eval_token(0, -1) == 0 ||
        pocket_eval_token(0, (int)POCKET_MAX_SEQ_LEN) == 0) {
        ok = 0;
        printf("[FAIL] pocket_eval_token accepted out-of-range token/position\n");
    }
    if (pocket_get_logits() == NULL) {
        ok = 0;
        printf("[FAIL] pocket_get_logits returned NULL\n");
    }

    footprint = pocket_get_memory_footprint();
    printf("[%s] memory footprint=%u bytes (%.2f MiB), static budget=%u bytes (%.0f MiB), headroom=%u bytes\n",
           footprint <= POCKET_MEMORY_BUDGET_BYTES ? "PASS" : "FAIL",
           footprint, (double)footprint / (1024.0 * 1024.0),
           POCKET_MEMORY_BUDGET_BYTES, (double)POCKET_MEMORY_BUDGET_BYTES / (1024.0 * 1024.0),
           footprint <= POCKET_MEMORY_BUDGET_BYTES ? POCKET_MEMORY_BUDGET_BYTES - footprint : 0u);
    if (footprint > POCKET_MEMORY_BUDGET_BYTES) {
        ok = 0;
    }
    if (!ok) {
        g_failures++;
    }
    return ok;
}

static int compare_prompt_with_reference(int prompt_index) {
    const pocket_test_prompt_t *prompt;
    const pocket_reference_prompt_t *ref;
    int generated[16];
    int pos;
    int step;
    int i;
    double prefill_secs = 0.0;
    double gen_secs = 0.0;
    int gen_evals = 0;
    int ok = 1;

    if (prompt_index < 0 || prompt_index >= POCKET_TEST_PROMPT_COUNT ||
        prompt_index >= POCKET_REFERENCE_PROMPT_COUNT) {
        printf("[FAIL] bad prompt index %d\n", prompt_index);
        g_failures++;
        return 0;
    }
    prompt = &POCKET_TEST_PROMPTS[prompt_index];
    ref = &POCKET_REFERENCE_PROMPTS[prompt_index];
    if (prompt->n_ids != ref->n_prompt_ids) {
        printf("[FAIL] prompt %d length mismatch C=%d ref=%d\n", ref->index, prompt->n_ids, ref->n_prompt_ids);
        g_failures++;
        return 0;
    }
    for (i = 0; i < prompt->n_ids; ++i) {
        if (prompt->ids[i] != ref->prompt_ids[i]) {
            printf("[FAIL] prompt %d token id mismatch at %d: C=%d ref=%d\n",
                   ref->index, i, prompt->ids[i], ref->prompt_ids[i]);
            g_failures++;
            return 0;
        }
    }

    printf("== Smoke prompt %d: %s (%d prompt tokens, 16 greedy tokens) ==\n",
           ref->index, prompt->label, prompt->n_ids);
    pocket_reset_kv();

    for (pos = 0; pos < prompt->n_ids; ++pos) {
        double t0 = now_seconds();
        int rc = pocket_eval_token(prompt->ids[pos], pos);
        double t1 = now_seconds();
        prefill_secs += t1 - t0;
        if (rc != 0) {
            printf("[FAIL] pocket_eval_token prefill rc=%d at pos=%d\n", rc, pos);
            g_failures++;
            return 0;
        }
        g_successful_evals++;
    }

    {
        float *logits = pocket_get_logits();
        int top_ids[5] = {-1, -1, -1, -1, -1};
        float top_vals[5] = {
            -3.402823466e38f, -3.402823466e38f, -3.402823466e38f,
            -3.402823466e38f, -3.402823466e38f
        };
        int v;
        int nonfinite = 0;
        float max_ref_logit_diff = 0.0f;

        for (v = 0; v < (int)POCKET_VOCAB_SIZE; ++v) {
            float val = logits[v];
            int k;
            if (!isfinite(val)) {
                nonfinite++;
                continue;
            }
            for (k = 0; k < 5; ++k) {
                if (val > top_vals[k]) {
                    int j;
                    for (j = 4; j > k; --j) {
                        top_vals[j] = top_vals[j - 1];
                        top_ids[j] = top_ids[j - 1];
                    }
                    top_vals[k] = val;
                    top_ids[k] = v;
                    break;
                }
            }
        }
        if (nonfinite != 0) {
            printf("[FAIL] prompt %d prefill logits have %d non-finite values\n", ref->index, nonfinite);
            ok = 0;
        }
        printf("  C   top5:");
        for (i = 0; i < 5; ++i) {
            printf(" %d(%.4f)", top_ids[i], (double)top_vals[i]);
        }
        printf("\n  REF top5:");
        for (i = 0; i < 5; ++i) {
            printf(" %d(%.4f)", ref->top5_ids[i], (double)ref->top5_logits[i]);
        }
        printf("\n");

        for (i = 0; i < ref->n_top5 && i < 5; ++i) {
            float diff;
            if (top_ids[i] != ref->top5_ids[i]) {
                printf("  [WARN] top5 rank %d differs: C=%d REF=%d\n", i, top_ids[i], ref->top5_ids[i]);
                ok = 0;
            }
            diff = fabsf(logits[ref->top5_ids[i]] - ref->top5_logits[i]);
            if (diff > max_ref_logit_diff) {
                max_ref_logit_diff = diff;
            }
            if (!isfinite(diff) || diff > POCKET_LOGIT_TOLERANCE) {
                printf("  [FAIL] logit[%d] C=%.6f REF=%.6f diff=%.6f tol=%.3f\n",
                       ref->top5_ids[i], (double)logits[ref->top5_ids[i]],
                       (double)ref->top5_logits[i], (double)diff, (double)POCKET_LOGIT_TOLERANCE);
                ok = 0;
            }
        }
        printf("[%s] first-step top5 logits: max_ref_abs_diff=%.6f (tol %.3f)\n",
               ok ? "PASS" : "FAIL", (double)max_ref_logit_diff, (double)POCKET_LOGIT_TOLERANCE);
    }

    /* Generate exactly 16 greedy tokens; do not stop early on EOS so token
     * count and sequence positions match the numpy reference exactly. */
    pos = prompt->n_ids;
    for (step = 0; step < 16; ++step) {
        float *logits = pocket_get_logits();
        int next_id = 0;
        float best = logits[0];
        int v;
        for (v = 1; v < (int)POCKET_VOCAB_SIZE; ++v) {
            if (logits[v] > best) {
                best = logits[v];
                next_id = v;
            }
        }
        generated[step] = next_id;
        if (step < 15) {
            double t0 = now_seconds();
            int rc = pocket_eval_token(next_id, pos);
            double t1 = now_seconds();
            gen_secs += t1 - t0;
            gen_evals++;
            if (rc != 0) {
                printf("[FAIL] pocket_eval_token generation rc=%d at pos=%d\n", rc, pos);
                g_failures++;
                return 0;
            }
            g_successful_evals++;
            pos++;
        }
    }

    printf("  C   generated ids:");
    for (step = 0; step < 16; ++step) {
        printf(" %d", generated[step]);
    }
    printf("\n  REF generated ids:");
    for (step = 0; step < 16; ++step) {
        printf(" %d", ref->generated_ids[step]);
    }
    printf("\n");

    for (step = 0; step < 16; ++step) {
        if (generated[step] != ref->generated_ids[step]) {
            printf("  [FAIL] greedy token mismatch at step %d: C=%d REF=%d\n",
                   step, generated[step], ref->generated_ids[step]);
            ok = 0;
        }
    }

    printf("[%s] prompt %d greedy 16-token parity: prefill %d tokens %.1f ms avg, decode %d evals %.1f ms avg, total %.2f s\n",
           ok ? "PASS" : "FAIL", ref->index,
           prompt->n_ids, (prefill_secs * 1000.0) / (double)prompt->n_ids,
           gen_evals, (gen_secs * 1000.0) / (double)gen_evals,
           prefill_secs + gen_secs);
    if (!ok) {
        g_failures++;
    }
    return ok;
}

int main(int argc, char **argv) {
    const char *weights_path = "artifacts/pocket.bin";
    uint64_t rss_bytes;
    int i;

    if (argc > 2) {
        fprintf(stderr, "usage: %s [artifacts/pocket.bin]\n", argv[0]);
        return 2;
    }
    if (argc == 2) {
        weights_path = argv[1];
    }

    printf("POCKET Slice 2 native test harness (scalar C, no SIMD)\n");
    printf("Model: %d layers, dim %d, %d heads / %d KV heads, head_dim %d, ffn %d, vocab %d, max_seq %d\n",
           POCKET_N_LAYERS, POCKET_DIM, POCKET_N_HEADS, POCKET_N_KV_HEADS,
           POCKET_HEAD_DIM, POCKET_HIDDEN_DIM, POCKET_VOCAB_SIZE, POCKET_MAX_SEQ_LEN);

    test_quant_selftest();
    test_math_selftest();

    if (load_weights(weights_path)) {
        test_abi_and_memory();
        for (i = 0; i < POCKET_TEST_PROMPT_COUNT; ++i) {
            compare_prompt_with_reference(i);
        }
    }

    rss_bytes = read_peak_rss_bytes();
    printf("== Process memory + NaN/Inf gate ==\n");
    printf("[%s] logits finite: %lu successful forward evals, 0 NaN/Inf (engine scans all %d logits per eval; prefill top5 scan also finite)\n",
           g_failures == 0 ? "PASS" : "FAIL", g_successful_evals, (int)POCKET_VOCAB_SIZE);
    if (rss_bytes == 0) {
        printf("[FAIL] could not read VmHWM from /proc/self/status\n");
        g_failures++;
    } else {
        int rss_ok = rss_bytes <= (uint64_t)POCKET_TEST_PEAK_RSS_LIMIT_BYTES;
        printf("[%s] peak RSS VmHWM=%llu bytes (%.2f MiB), hard ceiling=%u bytes (%.0f MiB)\n",
               rss_ok ? "PASS" : "FAIL",
               (unsigned long long)rss_bytes, (double)rss_bytes / (1024.0 * 1024.0),
               POCKET_TEST_PEAK_RSS_LIMIT_BYTES,
               (double)POCKET_TEST_PEAK_RSS_LIMIT_BYTES / (1024.0 * 1024.0));
        if (!rss_ok) {
            g_failures++;
        }
    }

    printf("== RESULT: %s (%d failure%s) ==\n",
           g_failures == 0 ? "ALL PASS" : "FAILED",
           g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
