#include "afr_internal.hpp"
#include <cstdint>

extern "C" {

AFR_API AfrBridgeHandle* afr_bridge_create(const AfrBridgeConfig* cfg) {
    if (!cfg || cfg->abi_version != AFR_ABI_VERSION) return nullptr;
    auto* handle = new AfrBridgeHandle{ new afr::BridgeState(*cfg) };
    return handle;
}

AFR_API void afr_bridge_destroy(AfrBridgeHandle* handle) {
    if (!handle) return;
#if defined(AFR_HAS_LLAMA)
    afr::release_model(handle->impl);
#endif
    delete handle->impl;
    delete handle;
}

AFR_API void afr_bridge_set_decision(
    AfrBridgeHandle* handle,
    uint32_t step_id,
    uint32_t token_idx,
    uint8_t  phase,
    uint8_t  provenance
) {
    if (!handle || !handle->impl) return;
    handle->impl->active_step_id.store(step_id, std::memory_order_relaxed);
    handle->impl->active_token_idx.store(token_idx, std::memory_order_relaxed);
    handle->impl->active_prov.store(provenance, std::memory_order_relaxed);
    handle->impl->active_phase.store(phase, std::memory_order_release);
}

AFR_API void afr_bridge_clear_decision(AfrBridgeHandle* handle) {
    if (!handle || !handle->impl) return;
    handle->impl->active_phase.store(AFR_PHASE_NONE, std::memory_order_release);
}

AFR_API int32_t afr_bridge_set_patch(
    AfrBridgeHandle* handle,
    uint16_t         layer_idx,
    float            scale_factor
) {
    if (!handle || !handle->impl) return -1;
    if (scale_factor < -1.5f || scale_factor > 1.5f) return -2; /* Conservative guardrail */
    handle->impl->patch_layer.store(layer_idx, std::memory_order_relaxed);
    handle->impl->patch_scale.store(scale_factor, std::memory_order_relaxed);
    handle->impl->patch_active.store(1, std::memory_order_release);
    return 0;
}

AFR_API void afr_bridge_clear_patch(AfrBridgeHandle* handle) {
    if (!handle || !handle->impl) return;
    handle->impl->patch_active.store(0, std::memory_order_release);
}

AFR_API int32_t afr_bridge_record_logits(
    AfrBridgeHandle* handle,
    uint16_t         layer_idx,
    const float*     raw_logits,
    const float*     masked_logits,
    size_t           vocab_size,
    float            layer_l2_norm,
    uint8_t          is_graph_reuse
) {
    if (!handle || !handle->impl) return -1;
    return afr::record_layer_event(
        handle->impl, layer_idx, raw_logits, masked_logits, vocab_size, layer_l2_norm, is_graph_reuse
    );
}

AFR_API size_t afr_bridge_drain_frames(
    AfrBridgeHandle*   handle,
    AfrTelemetryFrame* out_frames,
    size_t             max_frames
) {
    if (!handle || !handle->impl) return 0;
    return handle->impl->ring.drain(out_frames, max_frames);
}

AFR_API uint64_t afr_bridge_frames_written(const AfrBridgeHandle* handle) {
    return (handle && handle->impl) ? handle->impl->ring.written() : 0;
}

AFR_API uint64_t afr_bridge_frames_dropped(const AfrBridgeHandle* handle) {
    return (handle && handle->impl) ? handle->impl->ring.dropped() : 0;
}

AFR_API uint64_t afr_bridge_cb_eval_calls(const AfrBridgeHandle* handle) {
    return (handle && handle->impl) ? handle->impl->cb_eval_calls.load(std::memory_order_relaxed) : 0;
}

#if defined(AFR_HAS_LLAMA)
AFR_API void afr_bridge_attach_to_llama_params(
    AfrBridgeHandle*             handle,
    struct llama_context_params* params
) {
    if (!handle || !handle->impl || !params) return;
    afr::attach_llama_cb(handle->impl, params);
}
#endif

} /* extern "C" */
