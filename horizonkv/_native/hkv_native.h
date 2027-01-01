/*
 * HorizonKV Native C99 ABI Header (`hkv_native.h`)
 *
 * Declares every `pub export fn` exported by `libhkv_native`
 * (compiled from `horizonkv/_native/hkv_native.zig`, which re-exports
 * `hkv_radix.zig`, `hkv_wht.zig`, and `hkv_eps.zig`).
 *
 * Build shared library:
 *   zig build-lib -dynamic -OReleaseFast horizonkv/_native/hkv_native.zig
 */

#ifndef HORIZONKV_NATIVE_H
#define HORIZONKV_NATIVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* Constants & Radix Error Codes                                             */
/* ------------------------------------------------------------------------- */

#define HKV_NATIVE_VERSION            600
#define HKV_RADIX_ABI_VERSION         1
#define HKV_RADIX_FORMAT_VERSION      1u
#define HKV_RADIX_NODE_HEADER_BYTES   160u
#define HKV_RADIX_FLAG_HAS_INDEX      (1u << 0)
#define HKV_RADIX_FLAG_HAS_RECURRENT  (1u << 1)
#define HKV_RADIX_FLAG_ENCRYPTED      (1u << 2)

#define HKV_WHT_ABI_VERSION           1
#define HKV_EPS_ABI_VERSION           1

/* hkv_radix_verify_record() error codes */
#define HKV_RADIX_OK                  0
#define HKV_RADIX_ERR_INVALID_ARG    -1
#define HKV_RADIX_ERR_TOO_SHORT      -2
#define HKV_RADIX_ERR_BAD_MAGIC      -3
#define HKV_RADIX_ERR_BAD_VERSION    -4
#define HKV_RADIX_ERR_MALFORMED_HDR  -5
#define HKV_RADIX_ERR_KEY_MISMATCH   -6
#define HKV_RADIX_ERR_LEN_MISMATCH   -7
#define HKV_RADIX_ERR_SHA_MISMATCH   -8

/* ------------------------------------------------------------------------- */
/* 1. Core Capabilities, Batch AES-256-GCM AEAD, Parallel pread & Box SIMD   */
/* ------------------------------------------------------------------------- */

int hkv_native_version(void);
int hkv_has_simd(void);
int hkv_has_aead(void);

int hkv_aead_encrypt_records(
    const uint8_t *key32,
    const uint8_t *aad_prefix,
    size_t aad_prefix_len,
    uint32_t epoch,
    uint64_t start_idx,
    size_t count,
    size_t plain_rec_bytes,
    const uint8_t *in_plain,
    uint8_t *out_enc,
    int num_threads
);

int hkv_aead_decrypt_records(
    const uint8_t *key32,
    const uint8_t *aad_prefix,
    size_t aad_prefix_len,
    uint32_t max_epoch,
    const int64_t *floor_cuts,
    const uint32_t *floor_eps,
    size_t n_floors,
    uint64_t span_start_idx,
    size_t span_count,
    const int32_t *rel_indices,
    size_t out_count,
    size_t plain_rec_bytes,
    const uint8_t *in_enc,
    uint8_t *out_plain,
    int num_threads,
    uint64_t *out_failed_rec_id
);

int hkv_pread_parallel(
    int fd,
    uint8_t *out_buf,
    size_t length,
    int64_t offset,
    int num_threads
);

int hkv_dcbox_score_mla(
    const float *qc,
    const float *qpe,
    int nq,
    int d_c,
    int d_pe,
    const uint8_t *raw_boxes,
    size_t rec_stride,
    size_t n_boxes,
    float *out_ub,
    float *out_mid,
    int num_threads
);

int hkv_sbox_score_qwen4(
    const float *q_f,
    int h_idx,
    int di,
    const uint8_t *raw_sboxes,
    size_t rec_stride,
    size_t n_sboxes,
    float inv_sq,
    float *out_ub,
    float *out_mid
);

/* ------------------------------------------------------------------------- */
/* 2. Chained-Key Radix Cold-Tier Primitives (`hkv_radix.zig`, Issue #28)    */
/* ------------------------------------------------------------------------- */

int hkv_radix_abi_version(void);

int hkv_radix_root_key(
    uint32_t format_version,
    uint32_t page_tokens,
    const uint8_t *model_fp32,
    const uint8_t *schema_hash32,
    uint8_t *out_key32
);

int hkv_radix_chain_key(
    const uint8_t *parent_key32,
    const uint32_t *token_ids,
    size_t n_tokens,
    uint8_t *out_key32
);

ptrdiff_t hkv_radix_chain_pages(
    const uint8_t *root_key32,
    const uint32_t *token_ids,
    size_t n_tokens,
    uint32_t page_tokens,
    uint8_t *out_keys32,
    size_t max_pages
);

int hkv_radix_encode_header(
    uint8_t *header_out160,
    uint32_t format_version,
    uint32_t page_tokens,
    uint32_t n_tokens,
    uint32_t flags,
    uint32_t depth_pages,
    uint64_t prefix_tokens,
    uint64_t kv_bytes,
    uint64_t index_bytes,
    uint64_t recurrent_bytes,
    const uint8_t *node_key32,
    const uint8_t *parent_key32,
    const uint8_t *payload,
    size_t payload_len
);

int hkv_radix_verify_record(
    const uint8_t *record,
    size_t record_len,
    const uint8_t *expected_node_key32,
    uint32_t *out_page_tokens,
    uint32_t *out_n_tokens,
    uint32_t *out_flags,
    uint32_t *out_depth_pages,
    uint64_t *out_prefix_tokens,
    uint64_t *out_kv_bytes,
    uint64_t *out_index_bytes,
    uint64_t *out_recurrent_bytes,
    uint8_t *out_node_key32,
    uint8_t *out_parent_key32
);

int hkv_radix_score_xq_bounds(
    const float *q_f,
    int h_idx,
    int di,
    const uint8_t *raw_xq,
    size_t rec_stride,
    size_t n_keys,
    double inv_sq,
    double *out_lo,
    double *out_hi
);

/* ------------------------------------------------------------------------- */
/* 3. Mean-Centered Fast Walsh-Hadamard 2/3/4-Bit + QJL (`hkv_wht.zig`)      */
/* ------------------------------------------------------------------------- */

int hkv_wht_abi_version(void);

int hkv_wht_rht_forward(
    float *data,
    size_t n_rows,
    size_t dim,
    uint64_t seed
);

int hkv_wht_rht_inverse(
    float *data,
    size_t n_rows,
    size_t dim,
    uint64_t seed
);

int hkv_wht_quantize_batch(
    const float *in_f32,
    size_t n_rows,
    size_t dim,
    int bits,
    uint64_t seed,
    int with_qjl,
    uint64_t qjl_seed,
    uint8_t *out_bytes,
    size_t out_len
);

int hkv_wht_dequantize_batch(
    const uint8_t *in_bytes,
    size_t in_len,
    size_t n_rows,
    size_t dim,
    int bits,
    uint64_t seed,
    int with_qjl,
    int invert_rht,
    float *out_f32
);

int hkv_wht_score_keys(
    const float *q_in,
    size_t n_queries,
    size_t dim,
    const uint8_t *in_bytes,
    size_t in_len,
    size_t n_keys,
    int bits,
    uint64_t seed,
    int with_qjl,
    uint64_t qjl_seed,
    float *out_scores
);

/* ------------------------------------------------------------------------- */
/* 4. Zero-Drop Value Moment Residual & Certified Bounds (`hkv_eps.zig`)     */
/* ------------------------------------------------------------------------- */

int hkv_eps_abi_version(void);

int hkv_eps_score_moment_boxes(
    const float *q,
    size_t dim,
    const uint8_t *raw_boxes,
    size_t rec_stride,
    size_t n_blocks,
    double attn_scale,
    double *out_ub,
    double *out_jensen_lb,
    double *out_rho_v
);

int hkv_eps_accumulate_value_residual(
    const uint8_t *raw_boxes,
    size_t raw_len,
    size_t rec_stride,
    size_t dim,
    const int32_t *pruned_ids,
    const double *w_tilde,
    size_t n_pruned,
    double *out_num_add
);

#ifdef __cplusplus
}
#endif

#endif /* HORIZONKV_NATIVE_H */
