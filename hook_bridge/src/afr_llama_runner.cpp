#if defined(AFR_HAS_LLAMA)

#include "afr_abi.h"
#include "afr_internal.hpp"
#include "afr_json_phase.h"
#include "llama.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace afr {

void release_model(BridgeState* state) {
    if (!state || !state->model) return;
    llama_model_free(state->model);
    state->model = nullptr;
    state->token_pieces.clear();
    llama_backend_free();
}

} /* namespace afr */

namespace {

constexpr int32_t kBatch = 256;
constexpr int32_t kDefaultMaxTokens = 96;

/* The model stays loaded on the bridge, so a suite or a replay pays for one load. */
int32_t ensure_model(afr::BridgeState* st, const char* path, int32_t n_gpu_layers) {
    const int32_t ngl = std::max(n_gpu_layers, 0);
    if (st->model && st->model_path == path && st->model_gpu_layers == ngl) return 0;
    afr::release_model(st);

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    st->model = llama_model_load_from_file(path, mparams);
    if (!st->model) {
        llama_backend_free();
        return -2;
    }
    st->model_path = path;
    st->model_gpu_layers = ngl;

    const llama_vocab* vocab = llama_model_get_vocab(st->model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    st->token_pieces.assign(static_cast<size_t>(n_vocab), std::string());
    char buf[256];
    for (int32_t id = 0; id < n_vocab; ++id) {
        const int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, false);
        if (n > 0) st->token_pieces[static_cast<size_t>(id)].assign(buf, static_cast<size_t>(n));
    }
    return 0;
}

struct Session {
    AfrBridgeHandle*         handle = nullptr;
    afr::BridgeState*        st = nullptr;
    llama_context*           ctx = nullptr;
    llama_batch_ext*         batch = nullptr;
    const llama_vocab*       vocab = nullptr;
    int32_t                  n_vocab = 0;
    int32_t                  max_tokens = 0;
    std::vector<llama_token> tokens;

    Session() = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session() {
        if (handle) {
            afr_bridge_clear_patch(handle);
            afr_bridge_clear_decision(handle);
        }
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
    }

    int32_t open(AfrBridgeHandle* h, const char* prompt, int32_t limit) {
        handle = h;
        st = h->impl;
        vocab = llama_model_get_vocab(st->model);
        n_vocab = llama_vocab_n_tokens(vocab);
        max_tokens = limit > 0 ? limit : kDefaultMaxTokens;

        const int32_t len = static_cast<int32_t>(std::strlen(prompt));
        tokens.resize(512);
        int32_t n = llama_tokenize(vocab, prompt, len, tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
        if (n < 0) { /* buffer too small: -n is the required size */
            tokens.resize(static_cast<size_t>(-n));
            n = llama_tokenize(vocab, prompt, len, tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
        }
        if (n <= 0) return -4;
        tokens.resize(static_cast<size_t>(n));

        const int32_t cores = static_cast<int32_t>(std::thread::hardware_concurrency());
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(std::max(1024, n + max_tokens + 1));
        cparams.n_batch = kBatch;
        cparams.n_threads = std::clamp(cores / 2, 1, 8);
        cparams.n_threads_batch = cparams.n_threads;
        afr_bridge_attach_to_llama_params(handle, &cparams);
        ctx = llama_init_from_model(st->model, cparams);
        if (!ctx) return -3;
        batch = llama_batch_ext_init(ctx);
        return batch ? 0 : -3;
    }

    /* Decodes `n` tokens starting at `pos`, split to fit n_batch; logits on the last one. */
    bool decode(const llama_token* toks, int32_t n, int32_t pos) {
        for (int32_t off = 0; off < n; off += kBatch) {
            const int32_t count = std::min(kBatch, n - off);
            llama_batch_ext_clear(batch);
            for (int32_t i = 0; i < count; ++i) {
                const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[off + i]);
                const llama_pos p = pos + off + i;
                llama_batch_ext_set_pos(batch, idx, &p);
                llama_batch_ext_set_output_logits(batch, idx, off + i == n - 1);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return false;
        }
        return true;
    }

    /* Everything but the last prompt token. No capture and no patch: those belong to the
     * decision token, which each branch decodes for itself. */
    bool prefill_prefix() {
        afr_bridge_clear_patch(handle);
        afr_bridge_clear_decision(handle);
        const int32_t n = static_cast<int32_t>(tokens.size()) - 1;
        return n == 0 || decode(tokens.data(), n, 0);
    }

    /* Decodes the last prompt token and then greedily generates one JSON tool call. */
    int32_t generate(uint32_t step_id, int32_t patch_layer, float patch_scale, std::string& out) {
        out.clear();
        if (patch_layer >= 0) {
            const int32_t rc = afr_bridge_set_patch(handle, static_cast<uint16_t>(patch_layer), patch_scale);
            if (rc != 0) return -7;
        } else {
            afr_bridge_clear_patch(handle);
        }

        const int32_t n_tok = static_cast<int32_t>(tokens.size());
        afr::JsonPhaseTracker tracker;
        afr::SlotConstraint slot = afr::slot_constraint(tracker);
        std::vector<float> masked(static_cast<size_t>(n_vocab));

        afr_bridge_set_decision(handle, step_id, 0, AFR_PHASE_TOOL_SELECT, AFR_PROV_USER_PROMPT);
        if (!decode(&tokens.back(), 1, n_tok - 1)) return -5;

        for (int32_t step = 0; step < max_tokens; ++step) {
            const float* logits = llama_get_logits_ith(ctx, -1);
            if (!logits) return -5;
            if (tracker.current_phase(step) != AFR_PHASE_NONE && slot.is_decision()) {
                record_masked(logits, slot, masked, step > 0);
            }

            const llama_token best = static_cast<llama_token>(std::max_element(logits, logits + n_vocab) - logits);
            if (llama_vocab_is_eog(vocab, best)) break;

            const std::string& piece = st->token_pieces[static_cast<size_t>(best)];
            out += piece;
            tracker.feed(piece.data(), piece.size());
            if (tracker.complete()) break;

            /* Label the next decode with the phase of the token it will predict. */
            slot = afr::slot_constraint(tracker);
            const uint8_t phase = tracker.current_phase(step + 1);
            if (phase != AFR_PHASE_NONE && slot.is_decision()) {
                afr_bridge_set_decision(handle, step_id, static_cast<uint32_t>(step + 1), phase, AFR_PROV_USER_PROMPT);
            } else {
                afr_bridge_clear_decision(handle);
            }
            if (!decode(&best, 1, n_tok + step)) return -5;
        }
        return 0;
    }

    void record_masked(const float* logits, const afr::SlotConstraint& slot, std::vector<float>& masked, bool reuse) {
        bool any = false;
        for (int32_t id = 0; id < n_vocab; ++id) {
            const size_t i = static_cast<size_t>(id);
            const bool ok = slot.allows(st->token_pieces[i]);
            masked[i] = ok ? logits[id] : -std::numeric_limits<float>::infinity();
            any = any || ok;
        }
        if (!any) return;
        afr_bridge_record_logits(
            handle, 999, logits, masked.data(), static_cast<size_t>(n_vocab), st->last_hidden_norm, reuse ? 1 : 0
        );
    }
};

void copy_text(const std::string& s, char* out, size_t cap) {
    const size_t n = std::min(s.size(), cap - 1);
    std::memcpy(out, s.data(), n);
    out[n] = '\0';
}

} /* namespace */

extern "C" {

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
) {
    if (!handle || !handle->impl || !model_path || !prompt || !out_text || out_text_cap == 0) return -1;
    out_text[0] = '\0';
    int32_t rc = ensure_model(handle->impl, model_path, n_gpu_layers);
    if (rc != 0) return rc;

    Session s;
    rc = s.open(handle, prompt, max_tokens);
    if (rc != 0) return rc;
    if (!s.prefill_prefix()) return -5;
    std::string text;
    rc = s.generate(1, patch_layer, patch_scale, text);
    if (rc == 0) copy_text(text, out_text, out_text_cap);
    return rc;
}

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
) {
    if (!handle || !handle->impl || !model_path || !prompt || !out_base_text || out_base_cap == 0 ||
        !out_patched_text || out_patched_cap == 0 || !out_kv_prefix_reused) {
        return -1;
    }
    out_base_text[0] = '\0';
    out_patched_text[0] = '\0';
    *out_kv_prefix_reused = 0;
    int32_t rc = ensure_model(handle->impl, model_path, n_gpu_layers);
    if (rc != 0) return rc;

    Session s;
    rc = s.open(handle, prompt, max_tokens);
    if (rc != 0) return rc;
    if (!s.prefill_prefix()) return -5;

    /*
     * Snapshot one token before the end of the prompt. Hybrid/recurrent memory cannot be
     * rolled back to an earlier position, so the snapshot is restored into fully cleared
     * memory; decoding the held-back token then regenerates the logits, which sequence
     * state does not include.
     */
    std::vector<uint8_t> snapshot;
    if (s.tokens.size() > 1) {
        snapshot.resize(llama_state_seq_get_size(s.ctx, 0));
        const size_t got = snapshot.empty()
            ? 0 : llama_state_seq_get_data(s.ctx, snapshot.data(), snapshot.size(), 0);
        snapshot.resize(got);
    }

    std::string text;
    rc = s.generate(1, -1, 1.0f, text);
    if (rc != 0) return rc;
    copy_text(text, out_base_text, out_base_cap);

    llama_memory_clear(llama_get_memory(s.ctx), true);
    const bool restored = !snapshot.empty() &&
        llama_state_seq_set_data(s.ctx, snapshot.data(), snapshot.size(), 0) > 0;
    if (!restored) {
        llama_memory_clear(llama_get_memory(s.ctx), true);
        if (!s.prefill_prefix()) return -5;
    }

    rc = s.generate(2, patch_layer, patch_scale, text);
    if (rc != 0) return rc;
    copy_text(text, out_patched_text, out_patched_cap);
    *out_kv_prefix_reused = restored ? 1 : 0;
    return 0;
}

} /* extern "C" */

#endif /* AFR_HAS_LLAMA */
