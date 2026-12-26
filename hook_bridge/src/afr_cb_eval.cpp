#include "afr_internal.hpp"
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(AFR_HAS_LLAMA)
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#endif

namespace afr {

int32_t record_layer_event(
    BridgeState* state,
    uint16_t layer_idx,
    const float* raw_logits,
    const float* masked_logits,
    size_t vocab_size,
    float layer_l2_norm,
    uint8_t is_graph_reuse
) {
    if (!state) return -1;
    state->cb_eval_calls.fetch_add(1u, std::memory_order_relaxed);

    const uint8_t phase = state->active_phase.load(std::memory_order_acquire);
    if (state->cfg.strict_decision_only &&
        phase != AFR_PHASE_TOOL_SELECT &&
        phase != AFR_PHASE_ARG_KEY &&
        phase != AFR_PHASE_ARG_VALUE) {
        return 0; /* Intentionally skip prose/non-decision tokens */
    }
    if (!state->is_target_layer(layer_idx)) {
        return 0;
    }

    const MetricSummary s = compute_metric_summary(
        raw_logits,
        (state->cfg.enable_mask_delta ? masked_logits : nullptr),
        vocab_size,
        layer_l2_norm,
        state->cfg.baseline_norm_ref,
        state->norm_hist,
        state->hist_count
    );
    state->push_hist(s.norm_share_pct);

    AfrTelemetryFrame frame{};
    frame.seq = state->seq.fetch_add(1u, std::memory_order_relaxed);
    frame.timestamp_ns = state->now_ns();
    frame.run_hash = state->cfg.run_hash;
    frame.step_id = state->active_step_id.load(std::memory_order_relaxed);
    frame.token_idx = state->active_token_idx.load(std::memory_order_relaxed);
    frame.layer_idx = layer_idx;
    frame.phase = phase;
    frame.provenance = state->active_prov.load(std::memory_order_relaxed);

    frame.top1_prob_pct = s.top1_prob_pct;
    frame.runner_up_margin_pct = s.runner_up_margin_pct;
    frame.mask_delta_pct = s.mask_delta_pct;
    frame.norm_share_pct = s.norm_share_pct;
    frame.baseline_percentile_pct = s.baseline_percentile_pct;

    frame.flags = 0u;
    if (masked_logits && state->cfg.enable_mask_delta) frame.flags |= 1u;
    if (is_graph_reuse) frame.flags |= 2u;

    frame.topk_count = s.topk_count;
    std::memcpy(frame.topk, s.topk, sizeof(frame.topk));

    return state->ring.try_push(frame) ? 1 : 0;
}

#if defined(AFR_HAS_LLAMA)
/*
 * Selective ggml evaluation callback registered OUTSIDE graph-reuse-only branches
 * so capture never silently stops after the first evaluation pass.
 */
static bool afr_ggml_cb_eval(struct ggml_tensor* t, bool ask, void* user_data) {
    auto* state = static_cast<BridgeState*>(user_data);
    if (!state || !t) return true;

    const uint8_t phase = state->active_phase.load(std::memory_order_acquire);
    const bool is_decision =
        (phase == AFR_PHASE_TOOL_SELECT ||
         phase == AFR_PHASE_ARG_KEY ||
         phase == AFR_PHASE_ARG_VALUE);

    if (ask) {
        /* Request evaluation ONLY for targeted layer outputs at decision tokens */
        if (!is_decision) return false;
        const char* name = t->name;
        if (!name || name[0] == '\0') return false;
        return (std::strncmp(name, "l_out-", 6) == 0 ||
                std::strncmp(name, "result_output", 13) == 0);
    }

    /*
     * Post-evaluation: compute compact L2 norm on the last (decision) token's fp32 row.
     * Tensor memory may be host- or device-resident (CUDA/other GPU backends); t->data is
     * then a device pointer that must never be dereferenced from host code. Route every
     * read/write through ggml_backend_tensor_get/set, which copy correctly for either case.
     */
    float norm_sq = 0.0f;
    float row_buf[4096];
    /* result_output's real vocab (~248K for Qwen3.5-9B) does not fit a stack array and would
     * be silently truncated by the 4096-wide row_buf used for hidden-state norms; heap-allocate
     * it to the tensor's actual width instead so auto-captured logits cover the full vocab. */
    static thread_local std::vector<float> vocab_buf;
    const float* auto_logits = nullptr;
    float* patch_target = nullptr;
    size_t auto_vocab = 0;
    int64_t last_row_off = 0;
    int64_t row_len = 0;
    bool have_row = false;
    const bool is_result_output = (std::strncmp(t->name, "result_output", 13) == 0);

    if (t->type == GGML_TYPE_F32 && t->data != nullptr && t->ne[0] > 0) {
        const int64_t n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
        const int64_t n_rows = n / t->ne[0];
        last_row_off = (n_rows > 1) ? (n_rows - 1) * t->ne[0] : 0;

        if (is_result_output) {
            row_len = t->ne[0];
            vocab_buf.resize(static_cast<size_t>(row_len));
            ggml_backend_tensor_get(t, vocab_buf.data(), last_row_off * sizeof(float), row_len * sizeof(float));
            have_row = true;
            for (int64_t i = 0; i < row_len; ++i) {
                norm_sq += vocab_buf[i] * vocab_buf[i];
            }
            auto_logits = vocab_buf.data();
            auto_vocab = static_cast<size_t>(row_len);
            patch_target = vocab_buf.data();
        } else {
            row_len = t->ne[0] < 4096 ? t->ne[0] : 4096;
            ggml_backend_tensor_get(t, row_buf, last_row_off * sizeof(float), row_len * sizeof(float));
            have_row = true;
            for (int64_t i = 0; i < row_len; ++i) {
                norm_sq += row_buf[i] * row_buf[i];
            }
            patch_target = row_buf;
        }
    }

    uint16_t layer_idx = 0;
    if (std::strncmp(t->name, "l_out-", 6) == 0) {
        layer_idx = static_cast<uint16_t>(std::atoi(t->name + 6));
    } else if (std::strncmp(t->name, "result_output", 13) == 0) {
        layer_idx = 999; /* Output head sentinel */
    }

    /* Live conservative activation patching on the last (decision) token's slice */
    if (state->patch_active.load(std::memory_order_acquire) &&
        state->patch_layer.load(std::memory_order_relaxed) == layer_idx &&
        t->type == GGML_TYPE_F32 && t->data != nullptr && have_row && row_len > 0 && patch_target) {
        const float scale = state->patch_scale.load(std::memory_order_relaxed);
        norm_sq = 0.0f;
        for (int64_t i = 0; i < row_len; ++i) {
            patch_target[i] *= scale;
            norm_sq += patch_target[i] * patch_target[i];
        }
        ggml_backend_tensor_set(t, patch_target, last_row_off * sizeof(float), row_len * sizeof(float));
        /* auto_logits aliases patch_target, so a patched result_output stays aligned with the write-back */
    }

    /* Mark graph-reuse pass=1 conservatively when seq > 0 on same step */
    const uint8_t is_reuse = (state->seq.load(std::memory_order_relaxed) > 0) ? 1 : 0;
    record_layer_event(
        state, layer_idx, auto_logits, nullptr, auto_vocab, std::sqrt(norm_sq), is_reuse
    );
    return true;
}

void attach_llama_cb(BridgeState* state, llama_context_params* params) {
    if (!state || !params) return;
    /* Registered unconditionally outside graph-reuse-only branches */
    params->cb_eval = afr_ggml_cb_eval;
    params->cb_eval_user_data = state;
}
#endif

} /* namespace afr */
