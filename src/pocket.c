/*
 * POCKET scalar transformer inference engine.
 *
 * SmolLM2-135M-Instruct (Llama architecture) for iOS 12.5.8 Safari WebAssembly:
 *   - pure scalar C, no SIMD, no pthreads, no filesystem, no libc/libm calls
 *   - on-the-fly block dequantization for Q5_0, Q8_0, Q4_K, Q6_K (plus F32)
 *   - single preallocated weights buffer; static KV cache and scratch
 *   - explicit bounds checks on every tensor descriptor before use
 *   - tied token embeddings used for both lookup and output projection
 *
 * Sampling (temperature/top-k) intentionally stays on the JavaScript side.
 * This engine returns logits only.
 */

#include "pocket.h"

#define POCKET_LAYOUT_TABLES 1
#include "pocket_layout.h"

/* ------------------------------------------------------------------------- */
/* Model-owned memory (single preallocated blob, static KV, static scratch)  */
/* ------------------------------------------------------------------------- */

static uint8_t g_weights[POCKET_WEIGHTS_BYTES] __attribute__((aligned(64)));

/* KV cache: [layer][pos][kv_dim] (fixed stride POCKET_MAX_SEQ_LEN = 256). */
static float g_kv_k[POCKET_N_LAYERS * POCKET_MAX_SEQ_LEN * POCKET_KV_DIM];
static float g_kv_v[POCKET_N_LAYERS * POCKET_MAX_SEQ_LEN * POCKET_KV_DIM];

/* Output logits (tied output projection through token_embd.weight). */
static float g_logits[POCKET_VOCAB_SIZE];

/* Forward-pass scratch. */
static float g_x[POCKET_DIM];
static float g_xb[POCKET_DIM];
static float g_q[POCKET_DIM];
static float g_k[POCKET_KV_DIM];
static float g_v[POCKET_KV_DIM];
static float g_attn[POCKET_DIM];
static float g_proj[POCKET_DIM];
static float g_gate[POCKET_HIDDEN_DIM];
static float g_up[POCKET_HIDDEN_DIM];
#define POCKET_BLOCK_MAX_ELEMS 256u

static float g_scores[POCKET_MAX_SEQ_LEN];
static float g_block_tmp[POCKET_BLOCK_MAX_ELEMS]; /* single-threaded on-the-fly block scratch */

/* RoPE cos/sin table for positions [0, max_seq_len) and 32 frequency pairs. */
static float g_rope_cos[POCKET_MAX_SEQ_LEN * POCKET_ROPE_HALF];
static float g_rope_sin[POCKET_MAX_SEQ_LEN * POCKET_ROPE_HALF];

static int g_initialized = 0;
static int g_max_seq_len = 0;
static float g_attn_scale = 0.0f;

/* ------------------------------------------------------------------------- */
/* Freestanding scalar helpers (no libc/libm)                                */
/* ------------------------------------------------------------------------- */

static uint16_t pocket_rd16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t pocket_rd32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static float pocket_rd_f32(const uint8_t *p) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = pocket_rd32(p);
    return v.f;
}

static int32_t pocket_signed8(uint8_t value) {
    return (value & 0x80u) ? (int32_t)value - 256 : (int32_t)value;
}

static int pocket_f32_is_finite(float x) {
    union {
        uint32_t u;
        float f;
    } v;
    v.f = x;
    return (v.u & 0x7F800000u) != 0x7F800000u;
}

/* IEEE-754 binary16 -> binary32, including subnormals/Inf/NaN. */
static float pocket_half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t shift = 0u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                shift++;
            }
            mant &= 0x03FFu;
            bits = sign | ((113u - shift) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    {
        union {
            uint32_t u;
            float f;
        } v;
        v.u = bits;
        return v.f;
    }
}

/* Newton sqrt in double, no libm call. Handles tiny/subnormal inputs. */
static float pocket_sqrtf(float x) {
    double xd;
    double y;
    float result_scale = 1.0f;
    union {
        float f;
        uint32_t u;
    } v;

    if (x != x) {
        return x;
    }
    if (x <= 0.0f) {
        return 0.0f;
    }

    if (x < 1.0e-30f) {
        /* Scale by 2^120 so subnormals become normal; undo with 2^-60. */
        x = x * 1.3292279957849158729e36f;
        result_scale = 8.6736173798840354721e-19f;
    }

    v.f = x;
    v.u = (v.u >> 1) + 0x1FC00000u;
    y = (double)v.f;
    xd = (double)x;
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    return (float)y * result_scale;
}

static float pocket_expf(float x) {
    double xd;
    double t;
    long long k;
    double r;
    double p;
    int e;
    union {
        uint32_t u;
        float f;
    } scale;

    if (x != x) {
        return x;
    }
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return 3.402823466e38f;
    }

    xd = (double)x;
    t = xd * 1.4426950408889634074;
    k = (long long)(t >= 0.0 ? t + 0.5 : t - 0.5);
    r = xd - (double)k * 0.69314718055994530942;

    /* Degree-7 Taylor for exp(r), |r| <= ln(2)/2. */
    p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0
        + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0)))))));

    e = (int)k + 127;
    if (e <= 0) {
        return 0.0f;
    }
    if (e >= 255) {
        return 3.402823466e38f;
    }
    scale.u = (uint32_t)e << 23;
    return (float)(p * (double)scale.f);
}

typedef struct {
    double sin_value;
    double cos_value;
} pocket_sincos_double_t;

/* Scalar sin/cos using quadrant reduction, double intermediates. */
static pocket_sincos_double_t pocket_sincos_double(double x) {
    const double inv_pi_2 = 0.63661977236758134308;
    const double pi_2 = 1.57079632679489661923;
    double q = x * inv_pi_2;
    long long n = (long long)(q >= 0.0 ? q + 0.5 : q - 0.5);
    double r = x - (double)n * pi_2;
    double r2 = r * r;
    double s = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0
        + r2 * (1.0 / 362880.0 + r2 * (-1.0 / 39916800.0))))));
    double c = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0
        + r2 * (1.0 / 40320.0 + r2 * (-1.0 / 3628800.0)))));
    int quadrant = (int)((n % 4 + 4) % 4);
    pocket_sincos_double_t result;

    switch (quadrant) {
        case 0:
            result.sin_value = s;
            result.cos_value = c;
            break;
        case 1:
            result.sin_value = c;
            result.cos_value = -s;
            break;
        case 2:
            result.sin_value = -s;
            result.cos_value = -c;
            break;
        default:
            result.sin_value = -c;
            result.cos_value = s;
            break;
    }
    return result;
}

static float pocket_silu(float x) {
    float e;
    if (x != x) {
        return x;
    }
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return x;
    }
    e = pocket_expf(-x);
    return x / (1.0f + e);
}

/* ------------------------------------------------------------------------- */
/* GGML quantization block layouts                                           */
/* ------------------------------------------------------------------------- */

#define QK8_0 32u
#define QK5_0 32u
#define QK_K 256u
#define Q4_K_SCALE_SIZE 12u

typedef struct {
    uint32_t elems;
    uint32_t bytes;
} pocket_block_info_t;

static pocket_block_info_t pocket_block_info(uint32_t type) {
    pocket_block_info_t info;
    info.elems = 0u;
    info.bytes = 0u;
    switch (type) {
        case POCKET_TYPE_F32:
            info.elems = 1u;
            info.bytes = 4u;
            break;
        case POCKET_TYPE_Q5_0:
            info.elems = QK5_0;
            info.bytes = 22u; /* fp16 d + 4B qh + 16B qs */
            break;
        case POCKET_TYPE_Q8_0:
            info.elems = QK8_0;
            info.bytes = 34u; /* fp16 d + 32B qs */
            break;
        case POCKET_TYPE_Q4_K:
            info.elems = QK_K;
            info.bytes = 144u; /* fp16 d, fp16 dmin, 12B scales, 128B qs */
            break;
        case POCKET_TYPE_Q6_K:
            info.elems = QK_K;
            info.bytes = 210u; /* 128B ql, 64B qh, 16B scales, fp16 d */
            break;
        default:
            break;
    }
    return info;
}

/* Q8_0: y[i] = d * qs[i], signed 8-bit quants. */
static void pocket_dequant_q8_0_block(const uint8_t *b, float *out) {
    float d = pocket_half_to_float(pocket_rd16(b));
    const uint8_t *qs = b + 2u;
    uint32_t i;
    for (i = 0u; i < QK8_0; ++i) {
        out[i] = d * (float)pocket_signed8(qs[i]);
    }
}

/*
 * Q5_0 layout (22 bytes):
 *   [0..1] fp16 d, [2..5] qh (32 high bits), [6..21] 16 bytes of nibble pairs.
 * First 16 elements use low nibbles and qh bits 0..15; next 16 use high
 * nibbles and qh bits 16..31. Quants are signed 5-bit (offset 16).
 */
static void pocket_dequant_q5_0_block(const uint8_t *b, float *out) {
    float d = pocket_half_to_float(pocket_rd16(b));
    uint32_t qh = pocket_rd32(b + 2u);
    const uint8_t *qs = b + 6u;
    uint32_t j;
    for (j = 0u; j < 16u; ++j) {
        uint32_t xh0 = ((qh >> j) << 4) & 0x10u;
        uint32_t xh1 = (qh >> (j + 12u)) & 0x10u;
        int32_t q0 = (int32_t)(((uint32_t)(qs[j] & 0x0Fu)) | xh0) - 16;
        int32_t q1 = (int32_t)(((uint32_t)(qs[j] >> 4)) | xh1) - 16;
        out[j] = d * (float)q0;
        out[j + 16u] = d * (float)q1;
    }
}

/* 6-bit packed scale/min for Q4_K's 8 sub-blocks of 32 elements.
 * Return value: bits [0..7] = scale, bits [8..15] = min. */
static uint32_t pocket_scale_min_k4(int j, const uint8_t *q) {
    uint32_t scale;
    uint32_t min_value;
    if (j < 4) {
        scale = (uint32_t)(q[j] & 63u);
        min_value = (uint32_t)(q[j + 4] & 63u);
    } else {
        scale = (uint32_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        min_value = (uint32_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
    return scale | (min_value << 8);
}

/*
 * Q4_K layout (144 bytes):
 *   [0..1] fp16 d, [2..3] fp16 dmin, [4..15] 12B packed 6-bit scales/mins,
 *   [16..143] 128B nibbles.
 * Each 64-element group uses two 32-element sub-blocks; low nibbles map to
 * the first sub-block (32 elements), high nibbles to the second.
 */
static void pocket_dequant_q4_K_block(const uint8_t *b, float *out) {
    float d = pocket_half_to_float(pocket_rd16(b));
    float dmin = pocket_half_to_float(pocket_rd16(b + 2u));
    const uint8_t *scales = b + 4u;
    const uint8_t *qs = b + 16u;
    uint32_t out_pos = 0u;
    uint32_t qpos = 0u;
    int is = 0;
    int group;

    for (group = 0; group < 4; ++group) {
        uint32_t packed1 = pocket_scale_min_k4(is + 0, scales);
        uint32_t packed2 = pocket_scale_min_k4(is + 1, scales);
        float d1 = d * (float)(packed1 & 0xFFu);
        float min1 = dmin * (float)((packed1 >> 8) & 0xFFu);
        float d2 = d * (float)(packed2 & 0xFFu);
        float min2 = dmin * (float)((packed2 >> 8) & 0xFFu);
        uint32_t l;

        for (l = 0u; l < 32u; ++l) {
            out[out_pos++] = d1 * (float)(qs[qpos + l] & 0x0Fu) - min1;
        }
        for (l = 0u; l < 32u; ++l) {
            out[out_pos++] = d2 * (float)(qs[qpos + l] >> 4) - min2;
        }
        qpos += 32u;
        is += 2;
    }
}

/*
 * Q6_K layout (210 bytes):
 *   [0..127] ql, [128..191] qh, [192..207] int8 scales[16], [208..209] fp16 d.
 * Two chunks of 128 elements; each chunk uses 64 ql bytes, 32 qh bytes and
 * 8 scales. 6-bit signed quants are centered at 32.
 */
static void pocket_dequant_q6_K_block(const uint8_t *b, float *out) {
    const uint8_t *ql = b;
    const uint8_t *qh = b + 128u;
    const uint8_t *scales_raw = b + 192u;
    float d = pocket_half_to_float(pocket_rd16(b + 208u));
    uint32_t out_pos = 0u;
    uint32_t ql_base = 0u;
    uint32_t qh_base = 0u;
    uint32_t sc_base = 0u;
    int chunk;

    for (chunk = 0; chunk < 2; ++chunk) {
        uint32_t l;
        for (l = 0u; l < 32u; ++l) {
            uint32_t is = l / 16u;
            uint32_t qb;
            int32_t q1;
            int32_t q2;
            int32_t q3;
            int32_t q4;
            uint8_t u1;
            uint8_t u2;
            uint8_t u3;
            uint8_t u4;
            const uint8_t *ql0 = ql + ql_base;
            const uint8_t *qh0 = qh + qh_base;
            int32_t s1;
            int32_t s2;
            int32_t s3;
            int32_t s4;

            qb = (uint32_t)qh0[l];
            u1 = (uint8_t)((ql0[l] & 0x0Fu) | (((qb >> 0) & 3u) << 4));
            u2 = (uint8_t)((ql0[l + 32u] & 0x0Fu) | (((qb >> 2) & 3u) << 4));
            u3 = (uint8_t)((ql0[l] >> 4) | (((qb >> 4) & 3u) << 4));
            u4 = (uint8_t)((ql0[l + 32u] >> 4) | (((qb >> 6) & 3u) << 4));

            q1 = (int32_t)u1 - 32;
            q2 = (int32_t)u2 - 32;
            q3 = (int32_t)u3 - 32;
            q4 = (int32_t)u4 - 32;

            s1 = pocket_signed8(scales_raw[sc_base + is + 0u]);
            s2 = pocket_signed8(scales_raw[sc_base + is + 2u]);
            s3 = pocket_signed8(scales_raw[sc_base + is + 4u]);
            s4 = pocket_signed8(scales_raw[sc_base + is + 6u]);

            out[out_pos + l + 0u] = d * (float)s1 * (float)q1;
            out[out_pos + l + 32u] = d * (float)s2 * (float)q2;
            out[out_pos + l + 64u] = d * (float)s3 * (float)q3;
            out[out_pos + l + 96u] = d * (float)s4 * (float)q4;
        }
        out_pos += 128u;
        ql_base += 64u;
        qh_base += 32u;
        sc_base += 8u;
    }
}

static int pocket_dequant_row(uint32_t type, const uint8_t *src, float *dst, uint32_t n) {
    pocket_block_info_t info;
    uint32_t pos;

    if (src == (const uint8_t *)0 || dst == (float *)0) {
        return -1;
    }
    info = pocket_block_info(type);
    if (info.elems == 0u || info.bytes == 0u || (n % info.elems) != 0u) {
        return -1;
    }

    if (type == POCKET_TYPE_F32) {
        for (pos = 0u; pos < n; ++pos) {
            dst[pos] = pocket_rd_f32(src + pos * 4u);
        }
        return 0;
    }

    for (pos = 0u; pos < n; pos += info.elems) {
        float *block_out = dst + pos;
        switch (type) {
            case POCKET_TYPE_Q8_0:
                pocket_dequant_q8_0_block(src, block_out);
                break;
            case POCKET_TYPE_Q5_0:
                pocket_dequant_q5_0_block(src, block_out);
                break;
            case POCKET_TYPE_Q4_K:
                pocket_dequant_q4_K_block(src, block_out);
                break;
            case POCKET_TYPE_Q6_K:
                pocket_dequant_q6_K_block(src, block_out);
                break;
            default:
                return -1;
        }
        src += info.bytes;
    }
    return 0;
}

static float pocket_dot_f32_row(const uint8_t *row, const float *x, uint32_t n) {
    float acc = 0.0f;
    uint32_t i;
    for (i = 0u; i < n; ++i) {
        acc += pocket_rd_f32(row + i * 4u) * x[i];
    }
    return acc;
}

/* Row-vs-vector dot product, dequantizing each block on the fly. */
static float pocket_dot_typed_row(uint32_t type, const uint8_t *row, const float *x, uint32_t n) {
    float acc = 0.0f;
    pocket_block_info_t info;
    uint32_t pos;

    if (type == POCKET_TYPE_F32) {
        return pocket_dot_f32_row(row, x, n);
    }
    info = pocket_block_info(type);
    if (info.elems == 0u || (n % info.elems) != 0u) {
        return 0.0f;
    }

    for (pos = 0u; pos < n; pos += info.elems) {
        const float *xp = x + pos;
        uint32_t i;

        if (type == POCKET_TYPE_Q8_0) {
            pocket_dequant_q8_0_block(row, g_block_tmp);
        } else if (type == POCKET_TYPE_Q5_0) {
            pocket_dequant_q5_0_block(row, g_block_tmp);
        } else if (type == POCKET_TYPE_Q4_K) {
            pocket_dequant_q4_K_block(row, g_block_tmp);
        } else if (type == POCKET_TYPE_Q6_K) {
            pocket_dequant_q6_K_block(row, g_block_tmp);
        } else {
            return 0.0f;
        }

        for (i = 0u; i < info.elems; ++i) {
            acc += g_block_tmp[i] * xp[i];
        }
        row += info.bytes;
    }
    return acc;
}

/* ------------------------------------------------------------------------- */
/* Layout validation and bounds checks                                       */
/* ------------------------------------------------------------------------- */

static int pocket_desc_in_bounds(const pocket_tensor_desc_t *d) {
    pocket_block_info_t info;
    uint32_t row_bytes;

    if (d == (const pocket_tensor_desc_t *)0) {
        return 0;
    }
    if (d->offset > POCKET_WEIGHTS_BYTES) {
        return 0;
    }
    if (d->nbytes > POCKET_WEIGHTS_BYTES - d->offset) {
        return 0;
    }
    if (d->rows == 0u || d->cols == 0u) {
        return 0;
    }
    if ((d->offset % POCKET_WEIGHT_ALIGNMENT) != 0u) {
        return 0;
    }
    if ((d->nbytes % d->rows) != 0u) {
        return 0;
    }
    info = pocket_block_info(d->type);
    if (info.elems == 0u) {
        return 0;
    }
    if ((d->cols % info.elems) != 0u) {
        return 0;
    }
    row_bytes = (d->cols / info.elems) * info.bytes;
    if ((d->nbytes / d->rows) != row_bytes) {
        return 0;
    }
    return 1;
}

static int pocket_validate_expected(const pocket_tensor_desc_t *d, uint32_t rows, uint32_t cols, uint32_t type) {
    if (!pocket_desc_in_bounds(d)) {
        return 0;
    }
    return d->rows == rows && d->cols == cols && d->type == type;
}

static int pocket_validate_layout(void) {
    static const uint32_t expected_rows[POCKET_ROLE_COUNT] = {
        1u,              /* attn_norm */
        POCKET_DIM,      /* attn_q */
        POCKET_KV_DIM,   /* attn_k */
        POCKET_KV_DIM,   /* attn_v */
        POCKET_DIM,      /* attn_output */
        1u,              /* ffn_norm */
        POCKET_HIDDEN_DIM, /* ffn_gate */
        POCKET_HIDDEN_DIM, /* ffn_up */
        POCKET_DIM       /* ffn_down */
    };
    static const uint32_t expected_cols[POCKET_ROLE_COUNT] = {
        POCKET_DIM,      /* attn_norm */
        POCKET_DIM,      /* attn_q */
        POCKET_DIM,      /* attn_k */
        POCKET_DIM,      /* attn_v */
        POCKET_DIM,      /* attn_output */
        POCKET_DIM,      /* ffn_norm */
        POCKET_DIM,      /* ffn_gate */
        POCKET_DIM,      /* ffn_up */
        POCKET_HIDDEN_DIM /* ffn_down */
    };
    int layer;
    int role;

    if (!pocket_desc_in_bounds(&POCKET_TOKEN_EMBD_DESC)) {
        return 0;
    }
    if (POCKET_TOKEN_EMBD_DESC.rows != POCKET_VOCAB_SIZE || POCKET_TOKEN_EMBD_DESC.cols != POCKET_DIM) {
        return 0;
    }
    if (!pocket_validate_expected(&POCKET_OUTPUT_NORM_DESC, 1u, POCKET_DIM, POCKET_TYPE_F32)) {
        return 0;
    }

    for (layer = 0; layer < POCKET_N_LAYERS; ++layer) {
        for (role = 0; role < POCKET_ROLE_COUNT; ++role) {
            const pocket_tensor_desc_t *d = &POCKET_LAYER_DESCS[layer][role];
            if (!pocket_desc_in_bounds(d)) {
                return 0;
            }
            if (d->rows != expected_rows[role] || d->cols != expected_cols[role]) {
                return 0;
            }
            if (role == POCKET_ROLE_ATTN_NORM || role == POCKET_ROLE_FFN_NORM) {
                if (d->type != POCKET_TYPE_F32) {
                    return 0;
                }
            } else if (d->type == POCKET_TYPE_F32) {
                return 0; /* matrices are quantized in this artifact */
            }
        }
    }
    return 1;
}

static uint32_t pocket_memory_footprint(void) {
    uint32_t total = 0u;
    total += (uint32_t)sizeof(g_weights);
    total += (uint32_t)sizeof(g_kv_k);
    total += (uint32_t)sizeof(g_kv_v);
    total += (uint32_t)sizeof(g_logits);
    total += (uint32_t)sizeof(g_x);
    total += (uint32_t)sizeof(g_xb);
    total += (uint32_t)sizeof(g_q);
    total += (uint32_t)sizeof(g_k);
    total += (uint32_t)sizeof(g_v);
    total += (uint32_t)sizeof(g_attn);
    total += (uint32_t)sizeof(g_proj);
    total += (uint32_t)sizeof(g_gate);
    total += (uint32_t)sizeof(g_up);
    total += (uint32_t)sizeof(g_scores);
    total += (uint32_t)sizeof(g_block_tmp);
    total += (uint32_t)sizeof(g_rope_cos);
    total += (uint32_t)sizeof(g_rope_sin);
    return total;
}

/* ------------------------------------------------------------------------- */
/* Forward pass kernels                                                      */
/* ------------------------------------------------------------------------- */

static void pocket_build_rope_tables(int max_seq_len) {
    int pos;
    int i;
    for (pos = 0; pos < max_seq_len; ++pos) {
        for (i = 0; i < POCKET_ROPE_HALF; ++i) {
            double angle = (double)pos * (double)POCKET_ROPE_INV_FREQ[i];
            pocket_sincos_double_t sc = pocket_sincos_double(angle);
            g_rope_sin[(uint32_t)pos * POCKET_ROPE_HALF + (uint32_t)i] = (float)sc.sin_value;
            g_rope_cos[(uint32_t)pos * POCKET_ROPE_HALF + (uint32_t)i] = (float)sc.cos_value;
        }
    }
}

static void pocket_rope_apply(float *vec, uint32_t n_heads, int pos) {
    const float *cos_row = &g_rope_cos[(uint32_t)pos * POCKET_ROPE_HALF];
    const float *sin_row = &g_rope_sin[(uint32_t)pos * POCKET_ROPE_HALF];
    uint32_t h;
    uint32_t i;

    /* GGUF Llama NORM rope: consecutive pairs (2i, 2i+1). */
    for (h = 0u; h < n_heads; ++h) {
        float *v = vec + h * POCKET_HEAD_DIM;
        for (i = 0u; i < POCKET_ROPE_HALF; ++i) {
            float x0 = v[2u * i];
            float x1 = v[2u * i + 1u];
            float c = cos_row[i];
            float s = sin_row[i];
            v[2u * i] = x0 * c - x1 * s;
            v[2u * i + 1u] = x0 * s + x1 * c;
        }
    }
}

static void pocket_rms_norm(const float *x, const uint8_t *weight_bytes, float *out) {
    float ss = 0.0f;
    float inv;
    uint32_t i;
    for (i = 0u; i < POCKET_DIM; ++i) {
        ss += x[i] * x[i];
    }
    inv = 1.0f / pocket_sqrtf(ss / (float)POCKET_DIM + POCKET_NORM_EPS);
    for (i = 0u; i < POCKET_DIM; ++i) {
        out[i] = (x[i] * inv) * pocket_rd_f32(weight_bytes + i * 4u);
    }
}

static int pocket_matvec_desc(const pocket_tensor_desc_t *desc, const float *x, float *y) {
    uint32_t row_bytes;
    uint32_t r;
    const uint8_t *base;

    if (!pocket_desc_in_bounds(desc)) {
        return -1;
    }
    if ((desc->type == POCKET_TYPE_F32 && sizeof(float) != 4u)) {
        return -1;
    }
    row_bytes = desc->nbytes / desc->rows;
    base = g_weights + desc->offset;
    for (r = 0u; r < desc->rows; ++r) {
        y[r] = pocket_dot_typed_row(desc->type, base + (uint64_t)r * row_bytes, x, desc->cols);
    }
    return 0;
}

static float *pocket_kv_ptr(float *cache, int layer, int pos, int kv_head) {
    uint32_t index = (((uint32_t)layer * POCKET_MAX_SEQ_LEN + (uint32_t)pos) * POCKET_KV_DIM)
                   + (uint32_t)kv_head * POCKET_HEAD_DIM;
    return cache + index;
}

static int pocket_forward_token(int token_id, int pos) {
    const pocket_tensor_desc_t *embd = &POCKET_TOKEN_EMBD_DESC;
    uint32_t row_bytes = embd->nbytes / embd->rows;
    uint32_t row_offset = (uint32_t)token_id * row_bytes;
    int layer;
    int i;

    /* Bounds check embedding row explicitly before dequantizing. */
    if (row_offset > embd->nbytes || row_bytes > embd->nbytes - row_offset) {
        return -5;
    }
    if (pocket_dequant_row(embd->type, g_weights + embd->offset + row_offset, g_x, POCKET_DIM) != 0) {
        return -5;
    }

    for (layer = 0; layer < POCKET_N_LAYERS; ++layer) {
        const pocket_tensor_desc_t *roles = POCKET_LAYER_DESCS[layer];
        uint32_t h;
        uint32_t d;

        /* Attention pre-norm. */
        pocket_rms_norm(g_x, g_weights + roles[POCKET_ROLE_ATTN_NORM].offset, g_xb);

        if (pocket_matvec_desc(&roles[POCKET_ROLE_ATTN_Q], g_xb, g_q) != 0) {
            return -6;
        }
        if (pocket_matvec_desc(&roles[POCKET_ROLE_ATTN_K], g_xb, g_k) != 0) {
            return -6;
        }
        if (pocket_matvec_desc(&roles[POCKET_ROLE_ATTN_V], g_xb, g_v) != 0) {
            return -6;
        }

        pocket_rope_apply(g_q, POCKET_N_HEADS, pos);
        pocket_rope_apply(g_k, POCKET_N_KV_HEADS, pos);

        /* Append K/V for this position to the layer KV cache. */
        for (h = 0u; h < POCKET_N_KV_HEADS; ++h) {
            float *kc = pocket_kv_ptr(g_kv_k, layer, pos, (int)h);
            float *vc = pocket_kv_ptr(g_kv_v, layer, pos, (int)h);
            const float *ks = g_k + h * POCKET_HEAD_DIM;
            const float *vs = g_v + h * POCKET_HEAD_DIM;
            volatile float *vkc = (volatile float *)kc;
            volatile float *vvc = (volatile float *)vc;
            for (d = 0u; d < POCKET_HEAD_DIM; ++d) {
                vkc[d] = ks[d];
                vvc[d] = vs[d];
            }
        }

        /* Grouped-query causal attention. */
        {
            const uint32_t group_size = POCKET_N_HEADS / POCKET_N_KV_HEADS;
            for (h = 0u; h < POCKET_N_HEADS; ++h) {
                uint32_t kv_head = h / group_size;
                const float *qh = g_q + h * POCKET_HEAD_DIM;
                float max_score;
                float sum;
                float inv_sum;
                int t;

                for (t = 0; t <= pos; ++t) {
                    const float *kt = pocket_kv_ptr(g_kv_k, layer, t, (int)kv_head);
                    float dot = 0.0f;
                    for (d = 0u; d < POCKET_HEAD_DIM; ++d) {
                        dot += qh[d] * kt[d];
                    }
                    g_scores[t] = dot * g_attn_scale;
                }

                max_score = g_scores[0];
                for (t = 1; t <= pos; ++t) {
                    if (g_scores[t] > max_score) {
                        max_score = g_scores[t];
                    }
                }

                sum = 0.0f;
                for (t = 0; t <= pos; ++t) {
                    float e = pocket_expf(g_scores[t] - max_score);
                    g_scores[t] = e;
                    sum += e;
                }
                if (!(sum > 0.0f) || !pocket_f32_is_finite(sum)) {
                    return -7;
                }
                inv_sum = 1.0f / sum;

                for (d = 0u; d < POCKET_HEAD_DIM; ++d) {
                    g_attn[h * POCKET_HEAD_DIM + d] = 0.0f;
                }
                for (t = 0; t <= pos; ++t) {
                    float p = g_scores[t] * inv_sum;
                    const float *vt = pocket_kv_ptr(g_kv_v, layer, t, (int)kv_head);
                    float *dst = g_attn + h * POCKET_HEAD_DIM;
                    for (d = 0u; d < POCKET_HEAD_DIM; ++d) {
                        dst[d] += p * vt[d];
                    }
                }
            }
        }

        if (pocket_matvec_desc(&roles[POCKET_ROLE_ATTN_OUTPUT], g_attn, g_proj) != 0) {
            return -6;
        }
        for (i = 0; i < POCKET_DIM; ++i) {
            g_x[i] += g_proj[i];
        }

        /* SwiGLU MLP. */
        pocket_rms_norm(g_x, g_weights + roles[POCKET_ROLE_FFN_NORM].offset, g_xb);
        if (pocket_matvec_desc(&roles[POCKET_ROLE_FFN_GATE], g_xb, g_gate) != 0) {
            return -6;
        }
        if (pocket_matvec_desc(&roles[POCKET_ROLE_FFN_UP], g_xb, g_up) != 0) {
            return -6;
        }
        for (i = 0; i < POCKET_HIDDEN_DIM; ++i) {
            g_gate[i] = pocket_silu(g_gate[i]) * g_up[i];
        }
        if (pocket_matvec_desc(&roles[POCKET_ROLE_FFN_DOWN], g_gate, g_proj) != 0) {
            return -6;
        }
        for (i = 0; i < POCKET_DIM; ++i) {
            g_x[i] += g_proj[i];
        }
    }

    /* Final RMSNorm. */
    pocket_rms_norm(g_x, g_weights + POCKET_OUTPUT_NORM_DESC.offset, g_xb);

    /* Tied output projection: token_embd.weight rows dot final hidden state. */
    if (pocket_matvec_desc(embd, g_xb, g_logits) != 0) {
        return -8;
    }

    for (i = 0; i < POCKET_VOCAB_SIZE; ++i) {
        if (!pocket_f32_is_finite(g_logits[i])) {
            return -9;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Public ABI                                                                */
/* ------------------------------------------------------------------------- */

uint8_t *pocket_get_weights_buf(uint32_t size_bytes) {
    if (size_bytes != POCKET_WEIGHTS_BYTES) {
        return (uint8_t *)0;
    }
    return g_weights;
}

uint32_t pocket_get_memory_footprint(void) {
    return pocket_memory_footprint();
}

void pocket_reset_kv(void) {
    volatile float *pk = (volatile float *)g_kv_k;
    volatile float *pv = (volatile float *)g_kv_v;
    uint32_t n = (uint32_t)(POCKET_N_LAYERS * POCKET_MAX_SEQ_LEN * POCKET_KV_DIM);
    uint32_t i;
    for (i = 0u; i < n; ++i) {
        pk[i] = 0.0f;
        pv[i] = 0.0f;
    }
}

int pocket_init(int max_seq_len) {
    g_initialized = 0;
    if (max_seq_len <= 0 || max_seq_len > (int)POCKET_MAX_SEQ_LEN) {
        return -1;
    }
    if (!pocket_validate_layout()) {
        return -2;
    }
    if (pocket_memory_footprint() > POCKET_MEMORY_BUDGET_BYTES) {
        return -3;
    }

    g_max_seq_len = max_seq_len;
    pocket_build_rope_tables(max_seq_len);
    g_attn_scale = 1.0f / pocket_sqrtf((float)POCKET_HEAD_DIM);
    pocket_reset_kv();
    g_initialized = 1;
    return 0;
}

int pocket_eval_token(int token_id, int pos) {
    if (!g_initialized) {
        return -1;
    }
    if (token_id < 0 || token_id >= (int)POCKET_VOCAB_SIZE) {
        return -2;
    }
    if (pos < 0 || pos >= g_max_seq_len || pos >= (int)POCKET_MAX_SEQ_LEN) {
        return -3;
    }
    return pocket_forward_token(token_id, pos);
}

float *pocket_get_logits(void) {
    return g_logits;
}

/* ------------------------------------------------------------------------- */
/* Native test hooks (compiled out of production Wasm builds)                */
/* ------------------------------------------------------------------------- */

#ifdef POCKET_TEST_HOOKS
int pocket_test_dequant_row(uint32_t type, const uint8_t *src, float *dst, int n) {
    if (n <= 0) {
        return -1;
    }
    return pocket_dequant_row(type, src, dst, (uint32_t)n);
}

int pocket_test_dot_row(uint32_t type, const uint8_t *row, const float *x, int n, float *out_dot) {
    if (row == (const uint8_t *)0 || x == (const float *)0 || out_dot == (float *)0 || n <= 0) {
        return -1;
    }
    *out_dot = pocket_dot_typed_row(type, row, x, (uint32_t)n);
    return 0;
}

float pocket_test_expf(float x) {
    return pocket_expf(x);
}

float pocket_test_sqrtf(float x) {
    return pocket_sqrtf(x);
}

float pocket_test_silu(float x) {
    return pocket_silu(x);
}

void pocket_test_sincos(double x, float *sin_out, float *cos_out) {
    pocket_sincos_double_t sc = pocket_sincos_double(x);
    if (sin_out != (float *)0) {
        *sin_out = (float)sc.sin_value;
    }
    if (cos_out != (float *)0) {
        *cos_out = (float)sc.cos_value;
    }
}

float pocket_test_half_to_float(uint16_t h) {
    return pocket_half_to_float(h);
}
#endif /* POCKET_TEST_HOOKS */
