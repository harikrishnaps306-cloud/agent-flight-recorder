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
    if (!state || !t) return !ask;

    const bool is_output = std::strncmp(t->name, "result_output", 13) == 0;
    if (!is_output && std::strncmp(t->name, "l_out-", 6) != 0) return !ask;
    const uint16_t layer_idx = is_output
        ? static_cast<uint16_t>(999) /* output head sentinel */
        : static_cast<uint16_t>(std::atoi(t->name + 6));

    const uint8_t phase = state->active_phase.load(std::memory_order_acquire);
    const bool is_decision =
        (phase == AFR_PHASE_TOOL_SELECT ||
         phase == AFR_PHASE_ARG_KEY ||
         phase == AFR_PHASE_ARG_VALUE);
    const bool patch_here = state->patch_active.load(std::memory_order_acquire) &&
        state->patch_layer.load(std::memory_order_relaxed) == layer_idx;

    /* Capture at decision tokens; an active patch applies to every token it covers. */
    if (ask) return is_decision || patch_here;
    if (t->type != GGML_TYPE_F32 || t->data == nullptr || t->ne[0] <= 0) return true;

    /*
     * Work on the last (decision) token's row. Tensor memory may be device-resident, where
     * t->data must never be dereferenced from host code, so every access goes through
     * ggml_backend_tensor_get/set. The buffer takes the tensor's real width: 4096 is too
     * small for vocabulary logits and for the hidden states of larger models.
     */
    static thread_local std::vector<float> row;
    const size_t width = static_cast<size_t>(t->ne[0]);
    const size_t offset = static_cast<size_t>(ggml_nrows(t) - 1) * width * sizeof(float);
    row.resize(width);
    ggml_backend_tensor_get(t, row.data(), offset, width * sizeof(float));

    if (patch_here) {
        const float scale = state->patch_scale.load(std::memory_order_relaxed);
        for (float& v : row) v *= scale;
        ggml_backend_tensor_set(t, row.data(), offset, width * sizeof(float));
    }
    if (!is_decision) return true;

    if (!is_output) {
        double norm_sq = 0.0;
        for (const float v : row) norm_sq += static_cast<double>(v) * v;
        state->last_hidden_norm = static_cast<float>(std::sqrt(norm_sq));
    }
    const uint8_t is_reuse = (state->seq.load(std::memory_order_relaxed) > 0) ? 1 : 0;
    record_layer_event(
        state, layer_idx, is_output ? row.data() : nullptr, nullptr, is_output ? width : 0,
        state->last_hidden_norm, is_reuse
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
