#ifndef AFR_ABI_H
#define AFR_ABI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #define AFR_API __declspec(dllexport)
#else
  #define AFR_API __attribute__((visibility("default")))
#endif

#define AFR_ABI_VERSION 1u
#define AFR_MAX_TOPK 8u
#define AFR_MAX_TARGET_LAYERS 16u
#define AFR_DEFAULT_RING_CAPACITY 4096u

/* Phase enum mirroring Rust AfrPhase (repr(u32)) */
typedef enum AfrPhase {
    AFR_PHASE_NONE         = 0,
    AFR_PHASE_TOOL_SELECT  = 1,
    AFR_PHASE_ARG_KEY      = 2,
    AFR_PHASE_ARG_VALUE    = 3,
    AFR_PHASE_OBSERVATION  = 4,
    AFR_PHASE_FINAL_ANSWER = 5
} AfrPhase;

/* Upstream provenance span classification */
typedef enum AfrProvenance {
    AFR_PROV_UNKNOWN          = 0,
    AFR_PROV_USER_PROMPT      = 1,
    AFR_PROV_SCHEMA_HINT      = 2,
    AFR_PROV_PRIOR_TOOL_OUT   = 3,
    AFR_PROV_SYSTEM_DIRECTIVE = 4
} AfrProvenance;

/* Compact candidate summary entry (no full vocab logits dumped) */
typedef struct AfrTopKEntry {
    int32_t token_id;
    float   prob_pct;       /* 0.0 - 100.0 */
} AfrTopKEntry;

/*
 * Fixed-size telemetry frame written into the lock-free SPSC shared-memory
 * ring buffer (C/C++ -> Rust). Exact layout MUST match Rust `AfrTelemetryFrame`.
 *
 * Size: 128 bytes (2 cache lines on x86_64) — zero heap allocation in hot path.
 */
typedef struct AfrTelemetryFrame {
    uint64_t seq;                    /* Monotonic sequence number */
    uint64_t timestamp_ns;           /* Monotonic timestamp */
    uint32_t run_hash;               /* Compact FNV-1a hash of run_id */
    uint32_t step_id;                /* Agent step index */
    uint32_t token_idx;              /* Token index in generation */
    uint16_t layer_idx;              /* Targeted layer index */
    uint8_t  phase;                  /* AfrPhase */
    uint8_t  provenance;             /* AfrProvenance */

    /* Normalized 0-100% summaries computed in hot path */
    float top1_prob_pct;             /* Softmax P(top1) * 100 */
    float runner_up_margin_pct;      /* (P(top1) - P(top2)) * 100 */
    float mask_delta_pct;            /* Total variation delta between raw & schema-masked dist * 100 */
    float norm_share_pct;            /* Layer L2 norm / running reference sum-of-norms * 100 */
    float baseline_percentile_pct;   /* Empirical CDF rank vs reference run * 100 */

    /* Flags: bit 0 = schema mask active, bit 1 = graph-reuse pass, bit 2 = poisoning spike */
    uint32_t flags;
    uint32_t topk_count;             /* <= AFR_MAX_TOPK */
    AfrTopKEntry topk[AFR_MAX_TOPK]; /* Compact top-k summary (64 bytes) */
} AfrTelemetryFrame;

/* Runtime hook configuration */
typedef struct AfrBridgeConfig {
    uint32_t abi_version;
    uint32_t ring_capacity;          /* Must be power of 2 */
    uint32_t target_layer_count;     /* <= AFR_MAX_TARGET_LAYERS */
    uint16_t target_layers[AFR_MAX_TARGET_LAYERS];
    uint8_t  enable_mask_delta;      /* 1 = compute raw vs constrained delta */
    uint8_t  strict_decision_only;   /* 1 = ignore non-decision prose tokens */
    uint8_t  reserved[2];
    float    baseline_norm_ref;      /* Reference sum-of-norms denominator */
    uint32_t run_hash;
} AfrBridgeConfig;

/* Opaque handle */
typedef struct AfrBridgeHandle AfrBridgeHandle;

/* Thin extern "C" lifecycle & hot-path API */
AFR_API AfrBridgeHandle* afr_bridge_create(const AfrBridgeConfig* cfg);
AFR_API void             afr_bridge_destroy(AfrBridgeHandle* handle);

/* Mark start/end of a decision-token boundary (tool_select, arg_key, arg_value) */
AFR_API void afr_bridge_set_decision(
    AfrBridgeHandle* handle,
    uint32_t step_id,
    uint32_t token_idx,
    uint8_t  phase,
    uint8_t  provenance
);
AFR_API void afr_bridge_clear_decision(AfrBridgeHandle* handle);

/*
 * Conservative live activation patch/scaling on a targeted layer (clamped to [-1.5, 1.5]).
 */
AFR_API int32_t afr_bridge_set_patch(
    AfrBridgeHandle* handle,
    uint16_t         layer_idx,
    float            scale_factor
);
AFR_API void afr_bridge_clear_patch(AfrBridgeHandle* handle);

/*
 * Hot-path logit summarizer: computes compact 0-100% metrics & writes a single
 * fixed-size frame into the lock-free ring buffer without copying raw logits.
 */
AFR_API int32_t afr_bridge_record_logits(
    AfrBridgeHandle* handle,
    uint16_t         layer_idx,
    const float*     raw_logits,
    const float*     masked_logits, /* nullable */
    size_t           vocab_size,
    float            layer_l2_norm,
    uint8_t          is_graph_reuse
);

/* Drain up to max_frames from the lock-free SPSC ring buffer into out_frames. */
AFR_API size_t afr_bridge_drain_frames(
    AfrBridgeHandle*   handle,
    AfrTelemetryFrame* out_frames,
    size_t             max_frames
);

/* Telemetry counters for health/overhead checks */
AFR_API uint64_t afr_bridge_frames_written(const AfrBridgeHandle* handle);
AFR_API uint64_t afr_bridge_frames_dropped(const AfrBridgeHandle* handle);
AFR_API uint64_t afr_bridge_cb_eval_calls(const AfrBridgeHandle* handle);

#if defined(AFR_HAS_LLAMA)
/* Attach selective ggml cb_eval hook outside graph-reuse-only branches */
struct llama_context_params;
AFR_API void afr_bridge_attach_to_llama_params(
    AfrBridgeHandle*             handle,
    struct llama_context_params* params
);

/*
 * Run real GGUF inference via libllama + cb_eval + optional layer activation patch.
 * Returns 0 on success, < 0 on error. Generated text is written to out_text.
 */
AFR_API int32_t afr_llama_run_prompt(
    AfrBridgeHandle* handle,
    const char*      model_path,
    const char*      prompt,
    int32_t          max_tokens,
    int32_t          n_gpu_layers,
    int32_t          patch_layer,
    float            patch_scale,
    char*            out_text,
    size_t           out_text_cap
);

/*
 * Counterfactual replay with genuine KV-prefix reuse: loads the model and
 * runs the prompt prefill exactly ONCE, snapshots the resulting KV cache for
 * sequence 0 via llama_state_seq_get_data, then forks TWO decode
 * continuations from that identical snapshot: one unpatched baseline and one
 * with `afr_bridge_set_patch(patch_layer, patch_scale)` active. Returns 0 on
 * success, < 0 on error. out_kv_prefix_reused is set to 1 iff the snapshot
 * was captured and reused for both branches (0 only on a fallback path).
 */
AFR_API int32_t afr_llama_run_prompt_compare(
    AfrBridgeHandle* handle,
    const char*      model_path,
    const char*      prompt,
    int32_t          max_tokens,
    int32_t          n_gpu_layers,
    int32_t          patch_layer,
    float            patch_scale,
    char*            out_base_text,
    size_t           out_base_cap,
    char*            out_patched_text,
    size_t           out_patched_cap,
    uint8_t*         out_kv_prefix_reused
);

/*
 * Single-model-load counterfactual replay: loads the GGUF weights once, then runs
 * two clean independent llama_context decodes (unpatched vs patched).
 */
AFR_API int32_t afr_llama_run_prompt_pair(
    AfrBridgeHandle* handle,
    const char*      model_path,
    const char*      prompt,
    int32_t          max_tokens,
    int32_t          n_gpu_layers,
    int32_t          patch_layer,
    float            patch_scale,
    char*            out_base_text,
    size_t           out_base_cap,
    char*            out_patch_text,
    size_t           out_patch_cap
);
#endif

#ifdef __cplusplus
}
#endif

#endif /* AFR_ABI_H */
