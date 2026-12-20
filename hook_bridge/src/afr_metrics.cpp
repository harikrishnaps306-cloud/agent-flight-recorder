#include "afr_internal.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace afr {

/*
 * Computes compact 0-100% metrics directly from raw/masked logits in the hot path.
 * Never copies or serializes full vocabulary tensors.
 *
 * Exact denominators:
 *  - top1_prob_pct:          100 * exp(z_top1 - max) / sum_j exp(z_j - max)
 *  - runner_up_margin_pct:   100 * (P(top1) - P(top2))
 *  - mask_delta_pct:         100 * 0.5 * sum_j |P_raw(j) - P_masked(j)|   (Total Variation)
 *  - norm_share_pct:         100 * clamp(layer_l2_norm / baseline_norm_ref, 0, 1)
 *  - baseline_percentile_pct: empirical CDF rank of norm_share_pct vs rolling buffer
 */
MetricSummary compute_metric_summary(
    const float* raw_logits,
    const float* masked_logits,
    size_t vocab_size,
    float layer_l2_norm,
    float baseline_norm_ref,
    const float* rolling_hist,
    size_t hist_count
) {
    MetricSummary out{};

    if (raw_logits && vocab_size > 0) {
        const float* active = masked_logits ? masked_logits : raw_logits;

        float max_raw = -std::numeric_limits<float>::infinity();
        float max_act = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < vocab_size; ++i) {
            if (raw_logits[i] > max_raw) max_raw = raw_logits[i];
            if (active[i] > max_act) max_act = active[i];
        }

        double sum_raw = 0.0;
        double sum_act = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            if (std::isfinite(raw_logits[i])) {
                sum_raw += std::exp(static_cast<double>(raw_logits[i] - max_raw));
            }
            if (std::isfinite(active[i])) {
                sum_act += std::exp(static_cast<double>(active[i] - max_act));
            }
        }
        if (sum_raw <= 0.0) sum_raw = 1.0;
        if (sum_act <= 0.0) sum_act = 1.0;

        /* Track top-k on the active (constrained) distribution */
        struct Cand { int32_t id; float p; };
        Cand top[AFR_MAX_TOPK]{};
        size_t filled = 0;

        double tv_sum = 0.0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const double p_raw = std::isfinite(raw_logits[i])
                ? std::exp(static_cast<double>(raw_logits[i] - max_raw)) / sum_raw
                : 0.0;
            const double p_act = std::isfinite(active[i])
                ? std::exp(static_cast<double>(active[i] - max_act)) / sum_act
                : 0.0;

            if (masked_logits) {
                tv_sum += std::abs(p_raw - p_act);
            }

            const float p_pct = static_cast<float>(p_act * 100.0);
            if (filled < AFR_MAX_TOPK || p_pct > top[AFR_MAX_TOPK - 1].p) {
                size_t pos = filled < AFR_MAX_TOPK ? filled : AFR_MAX_TOPK - 1;
                if (filled < AFR_MAX_TOPK) ++filled;
                top[pos] = { static_cast<int32_t>(i), p_pct };
                while (pos > 0 && top[pos].p > top[pos - 1].p) {
                    std::swap(top[pos], top[pos - 1]);
                    --pos;
                }
            }
        }

        out.topk_count = static_cast<uint32_t>(filled);
        for (size_t i = 0; i < filled; ++i) {
            out.topk[i].token_id = top[i].id;
            out.topk[i].prob_pct = top[i].p;
        }
        if (filled >= 1) {
            out.top1_prob_pct = top[0].p;
        }
        if (filled >= 2) {
            out.runner_up_margin_pct = std::max(0.0f, top[0].p - top[1].p);
        } else {
            out.runner_up_margin_pct = out.top1_prob_pct;
        }
        if (masked_logits) {
            out.mask_delta_pct = static_cast<float>(std::min(100.0, std::max(0.0, 50.0 * tv_sum)));
        }
    }

    const float denom = baseline_norm_ref > 1e-6f ? baseline_norm_ref : 1.0f;
    const float raw_share = (layer_l2_norm / denom) * 100.0f;
    out.norm_share_pct = std::min(100.0f, std::max(0.0f, raw_share));

    if (rolling_hist && hist_count > 0) {
        size_t leq = 0;
        for (size_t i = 0; i < hist_count; ++i) {
            if (rolling_hist[i] <= out.norm_share_pct) ++leq;
        }
        out.baseline_percentile_pct =
            static_cast<float>((static_cast<double>(leq) / static_cast<double>(hist_count)) * 100.0);
    }

    return out;
}

} /* namespace afr */
