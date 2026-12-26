#include "afr_abi.h"
#include "afr_json_phase.h"
#include "afr_ring_buffer.h"
/* These tests are asserts: keep them in Release builds, which define NDEBUG. */
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

static bool approx(float a, float b, float eps = 0.05f) {
    return std::fabs(a - b) <= eps;
}

int main() {
    /* 1. Frame size & ABI invariant (128 bytes, matches Rust repr(C)) */
    static_assert(sizeof(AfrTelemetryFrame) == 128, "AfrTelemetryFrame must be 128 bytes");

    /* 2. Lock-free SPSC ring buffer push, drain, wrap-around, and drop-on-full */
    {
        afr::SpscRingBuffer rb(16);
        assert(rb.capacity() == 16);
        for (uint64_t i = 0; i < 20; ++i) {
            AfrTelemetryFrame f{};
            f.seq = i;
            const bool ok = rb.try_push(f);
            if (i < 16) assert(ok);
            else assert(!ok);
        }
        assert(rb.written() == 16);
        assert(rb.dropped() == 4);

        AfrTelemetryFrame out[16]{};
        const size_t n = rb.drain(out, 16);
        assert(n == 16);
        assert(out[0].seq == 0 && out[15].seq == 15);
    }

    /* 3. Bridge lifecycle, strict_decision_only filter, logit metrics, and patch bounds */
    {
        AfrBridgeConfig cfg{};
        cfg.abi_version = AFR_ABI_VERSION;
        cfg.ring_capacity = 64;
        cfg.target_layer_count = 1;
        cfg.target_layers[0] = 24;
        cfg.enable_mask_delta = 1;
        cfg.strict_decision_only = 1;
        cfg.baseline_norm_ref = 18.0f;
        cfg.run_hash = 0x1234abcd;

        AfrBridgeHandle* h = afr_bridge_create(&cfg);
        assert(h != nullptr);

        /* Prose tokens (phase=NONE) must be skipped when strict_decision_only=1 */
        const float raw[4] = {5.2f, 2.0f, 0.9f, 0.5f};
        const float masked[4] = {5.2f, 0.3f, 0.1f, 0.0f};
        assert(afr_bridge_record_logits(h, 24, raw, masked, 4, 14.4f, 0) == 0);
        assert(afr_bridge_frames_written(h) == 0);

        /* Decision token on non-target layer 12 must be skipped */
        afr_bridge_set_decision(h, 1, 0, AFR_PHASE_TOOL_SELECT, AFR_PROV_USER_PROMPT);
        assert(afr_bridge_record_logits(h, 12, raw, masked, 4, 14.4f, 0) == 0);
        assert(afr_bridge_frames_written(h) == 0);

        /* Decision token on target layer 24 must be recorded with exact 0-100% metrics */
        assert(afr_bridge_record_logits(h, 24, raw, masked, 4, 14.4f, 1) == 1);
        assert(afr_bridge_frames_written(h) == 1);

        AfrTelemetryFrame out[4]{};
        assert(afr_bridge_drain_frames(h, out, 4) == 1);
        assert(out[0].layer_idx == 24);
        assert(approx(out[0].norm_share_pct, 80.0f));
        assert(out[0].top1_prob_pct > 95.0f);
        assert(out[0].mask_delta_pct > 1.0f);
        assert((out[0].flags & 3u) == 3u); /* mask active + graph reuse */

        /* Conservative steering/patch bounds must reject |scale| > 1.5 */
        assert(afr_bridge_set_patch(h, 24, 2.5f) == -2);
        assert(afr_bridge_set_patch(h, 24, 1.2f) == 0);
        afr_bridge_clear_patch(h);
        afr_bridge_clear_decision(h);
        afr_bridge_destroy(h);
    }

    /* 4. Structural JSON phase tracker (handles whitespace, escaped quotes, nested braces) */
    {
        afr::JsonPhaseTracker tr;
        assert(tr.current_phase(0) == AFR_PHASE_TOOL_SELECT);
        tr.feed("{\"tool\": \"query_records\", \"arguments\": { ", 42);
        assert(tr.current_phase(1) == AFR_PHASE_ARG_KEY);
        tr.feed("\"filter\": ", 10);
        assert(tr.current_phase(2) == AFR_PHASE_ARG_VALUE);
        tr.feed("\"a\\\":b,c\", ", 11); /* escaped quote + comma/colon inside string must not flip phase */
        assert(tr.current_phase(3) == AFR_PHASE_ARG_KEY);
        tr.feed("\"limit\": 100", 12);
        assert(tr.current_phase(4) == AFR_PHASE_ARG_VALUE);
        tr.feed("}}", 2);
        assert(tr.current_phase(5) == AFR_PHASE_NONE);
    }

    /* 5. Schema mask is evaluated at every tool/key/value slot, not only at step 0 */
    {
        afr::JsonPhaseTracker tr;
        auto feed = [&](const char* s) { tr.feed(s, std::strlen(s)); };
        auto slot = [&] { return afr::slot_constraint(tr); };

        assert(slot().is_decision() && slot().allows("{\"") && !slot().allows("Sure"));
        feed("{\"tool\": \"");
        assert(slot().is_decision() && slot().allows("query") && !slot().allows("delete"));
        feed("query_records");
        assert(slot().is_decision() && slot().allows("\",") && !slot().allows("_x"));
        feed("\"");
        assert(!slot().is_decision()); /* tool name finished, nothing left to choose */
        feed(", \"arguments\": {");
        assert(tr.tool == "\"query_records\"" && tr.current_phase(5) == AFR_PHASE_ARG_KEY);
        assert(slot().is_decision() && slot().allows(" \"") && !slot().allows("\"thresh"));
        feed("\"limit\":");
        assert(tr.current_phase(6) == AFR_PHASE_ARG_VALUE);
        assert(slot().is_decision() && slot().allows(" 5") && !slot().allows("\"5"));
        feed(" 5");
        assert(!slot().is_decision()); /* digits of a committed value are not a new choice */
        feed(", \"strict\": ");
        assert(slot().is_decision() && slot().allows("true") && !slot().allows("yes"));
        feed("true, \"filter\":\""); /* one token may close the key and open the value */
        assert(slot().is_decision() && slot().allows("west"));
        feed("a}b\"");
        assert(!tr.complete()); /* a brace inside a string does not close the object */
        feed("}}");
        assert(tr.complete());
    }

    std::printf("ALL C++ HOOK_BRIDGE TESTS PASSED.\n");
    return 0;
}
