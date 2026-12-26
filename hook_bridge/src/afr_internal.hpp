#ifndef AFR_INTERNAL_HPP
#define AFR_INTERNAL_HPP

#include "afr_abi.h"
#include "afr_ring_buffer.h"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(AFR_HAS_LLAMA)
struct llama_context_params;
struct llama_model;
#endif

namespace afr {

static constexpr size_t kHistSize = 256;

struct MetricSummary {
    float top1_prob_pct = 0.0f;
    float runner_up_margin_pct = 0.0f;
    float mask_delta_pct = 0.0f;
    float norm_share_pct = 0.0f;
    float baseline_percentile_pct = 50.0f;
    uint32_t topk_count = 0;
    AfrTopKEntry topk[AFR_MAX_TOPK]{};
};

struct BridgeState {
    AfrBridgeConfig cfg{};
    SpscRingBuffer ring;

    std::atomic<uint64_t> seq{0};
    std::atomic<uint64_t> cb_eval_calls{0};

    /* Active decision-token boundary context */
    std::atomic<uint8_t>  active_phase{AFR_PHASE_NONE};
    std::atomic<uint8_t>  active_prov{AFR_PROV_UNKNOWN};
    std::atomic<uint32_t> active_step_id{0};
    std::atomic<uint32_t> active_token_idx{0};

    /* Live conservative activation patch state */
    std::atomic<uint8_t>  patch_active{0};
    std::atomic<uint16_t> patch_layer{0};
    std::atomic<float>    patch_scale{1.0f};

    /* Rolling norm-share history for baseline_percentile_pct */
    float  norm_hist[kHistSize]{};
    size_t hist_pos{0};
    size_t hist_count{0};

    /* L2 norm of the most recently captured hidden-state row. Logit frames report this,
     * since a norm over vocabulary logits is not comparable with baseline_norm_ref. */
    float last_hidden_norm{0.0f};

#if defined(AFR_HAS_LLAMA)
    /* Model kept loaded across runs on this bridge; freed by release_model(). */
    llama_model* model{nullptr};
    std::string  model_path;
    int32_t      model_gpu_layers{0};
    std::vector<std::string> token_pieces;
#endif

    explicit BridgeState(const AfrBridgeConfig& c)
        : cfg(c), ring(c.ring_capacity > 0 ? c.ring_capacity : AFR_DEFAULT_RING_CAPACITY) {}

    bool is_target_layer(uint16_t layer_idx) const noexcept {
        if (cfg.target_layer_count == 0) return true;
        for (uint32_t i = 0; i < cfg.target_layer_count && i < AFR_MAX_TARGET_LAYERS; ++i) {
            if (cfg.target_layers[i] == layer_idx) return true;
        }
        return false;
    }

    uint64_t now_ns() const noexcept {
        const auto d = std::chrono::steady_clock::now().time_since_epoch();
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(d).count()
        );
    }

    void push_hist(float norm_share_pct) noexcept {
        norm_hist[hist_pos] = norm_share_pct;
        hist_pos = (hist_pos + 1) % kHistSize;
        if (hist_count < kHistSize) ++hist_count;
    }
};

MetricSummary compute_metric_summary(
    const float* raw_logits,
    const float* masked_logits,
    size_t vocab_size,
    float layer_l2_norm,
    float baseline_norm_ref,
    const float* rolling_hist,
    size_t hist_count
);

int32_t record_layer_event(
    BridgeState* state,
    uint16_t layer_idx,
    const float* raw_logits,
    const float* masked_logits,
    size_t vocab_size,
    float layer_l2_norm,
    uint8_t is_graph_reuse
);

#if defined(AFR_HAS_LLAMA)
void attach_llama_cb(BridgeState* state, llama_context_params* params);
void release_model(BridgeState* state);
#endif

} /* namespace afr */

struct AfrBridgeHandle {
    afr::BridgeState* impl;
};

#endif /* AFR_INTERNAL_HPP */
