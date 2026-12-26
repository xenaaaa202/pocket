#ifndef POCKET_H
#define POCKET_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Hard limits enforced by the scalar engine. */
#define POCKET_HARD_MAX_SEQ_LEN 256u
#define POCKET_MEMORY_BUDGET_BYTES (128u * 1024u * 1024u)

/*
 * Core POCKET Wasm/native ABI (see AGENTS.md).
 *
 * pocket_get_weights_buf(size_bytes):
 *   Returns the single preallocated buffer where the caller streams
 *   pocket.bin. Returns NULL unless size_bytes == exact model blob size.
 * pocket_init(max_seq_len):
 *   Validates the generated tensor layout, resets KV cache, builds RoPE
 *   tables. Returns 0 on success, negative on invalid input/layout/budget.
 * pocket_eval_token(token_id, pos):
 *   Runs one scalar transformer forward step for token_id at absolute
 *   sequence position pos. Updates KV cache; writes logits. Returns 0 on
 *   success, negative on invalid input or non-finite logits.
 * pocket_get_logits():
 *   Returns the internal float32 logits[vocab_size] buffer.
 * pocket_reset_kv():
 *   Clears the KV cache for a new conversation.
 */
uint8_t *pocket_get_weights_buf(uint32_t size_bytes);
int pocket_init(int max_seq_len);
int pocket_eval_token(int token_id, int pos);
float *pocket_get_logits(void);
void pocket_reset_kv(void);

/* Diagnostic: bytes owned by model buffers (weights, KV cache, scratch). */
uint32_t pocket_get_memory_footprint(void);

#ifdef POCKET_TEST_HOOKS
/* Native-only hooks used by src/test_native.c. Not built into web/pocket.wasm. */
int pocket_test_dequant_row(uint32_t type, const uint8_t *src, float *dst, int n);
int pocket_test_dot_row(uint32_t type, const uint8_t *row, const float *x, int n, float *out_dot);
float pocket_test_expf(float x);
float pocket_test_sqrtf(float x);
float pocket_test_silu(float x);
void pocket_test_sincos(double x, float *sin_out, float *cos_out);
float pocket_test_half_to_float(uint16_t h);
#endif

#ifdef __cplusplus
}
#endif

#endif /* POCKET_H */
