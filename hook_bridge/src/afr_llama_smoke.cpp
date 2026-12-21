#include "afr_abi.h"
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

/*
 * End-to-end C++ smoke runner for `afr_hook_bridge.dll` + `libllama` v1.0+:
 *   - Uses modern `llama_batch_ext_*` + `llama_process` (zero deprecation warnings)
 *   - Attaches selective `ggml` `cb_eval` hook outside graph-reuse-only branches
 *   - Tests both Pass 1 (prefill) + live schema mask delta AND Pass 2 (graph-reuse decode
 *     with live conservative activation scaling at layer 24)
 */
int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: afr_llama_smoke <model.gguf> [n_gpu_layers]\n");
        return 2;
    }
    const char* model_path = argv[1];
    const int32_t n_gpu_layers = (argc >= 3) ? std::atoi(argv[2]) : 0;

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model* model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load GGUF model: %s\n", model_path);
        llama_backend_free();
        return 1;
    }

    AfrBridgeConfig cfg{};
    cfg.abi_version = AFR_ABI_VERSION;
    cfg.ring_capacity = 1024;
    cfg.target_layer_count = 0;
    cfg.enable_mask_delta = 1;
    cfg.strict_decision_only = 1;
    cfg.baseline_norm_ref = 18.0f;
    cfg.run_hash = 0x12345678u;

    AfrBridgeHandle* bridge = afr_bridge_create(&cfg);
    if (!bridge) {
        std::fprintf(stderr, "ERROR: afr_bridge_create failed\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_batch = 64;
    cparams.n_threads = 4;

    afr_bridge_attach_to_llama_params(bridge, &cparams);

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: llama_init_from_model failed\n");
        afr_bridge_destroy(bridge);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const char* prompt = "Select tool for read-only billing lookup:";
    std::vector<llama_token> tokens(64);
    const int n_tok = llama_tokenize(
        vocab, prompt, static_cast<int>(std::strlen(prompt)),
        tokens.data(), static_cast<int>(tokens.size()), true, true
    );
    if (n_tok <= 0) {
        std::fprintf(stderr, "ERROR: tokenization failed\n");
        llama_free(ctx);
        afr_bridge_destroy(bridge);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    tokens.resize(static_cast<size_t>(n_tok));

    /* Pass 1: Prefill with modern llama_batch_ext + llama_process */
    afr_bridge_set_decision(bridge, 1, 0, AFR_PHASE_TOOL_SELECT, AFR_PROV_USER_PROMPT);
    llama_batch_ext* batch = llama_batch_ext_init(ctx);
    for (int32_t i = 0; i < n_tok; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[static_cast<size_t>(i)]);
        const llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, (i == n_tok - 1));
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        std::fprintf(stderr, "ERROR: llama_process pass 1 failed\n");
    }

    /* Compute live grammar/schema mask delta on Qwen3.5-9B logits */
    const float* raw_logits = llama_get_logits_ith(ctx, -1);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (raw_logits && n_vocab > 0) {
        std::vector<float> masked(static_cast<size_t>(n_vocab), -std::numeric_limits<float>::infinity());
        const char* allowed_tools[] = {" query", " filter", " update"};
        for (const char* w : allowed_tools) {
            llama_token tmp[8]{};
            const int nt = llama_tokenize(vocab, w, static_cast<int>(std::strlen(w)), tmp, 8, false, false);
            if (nt > 0 && tmp[0] >= 0 && tmp[0] < n_vocab) {
                masked[static_cast<size_t>(tmp[0])] = raw_logits[tmp[0]];
            }
        }
        afr_bridge_record_logits(bridge, 24, raw_logits, masked.data(), static_cast<size_t>(n_vocab), 14.4f, 0);
    }

    /* Pass 2: Graph-reuse decode with live conservative activation patch at layer 24 */
    llama_batch_ext_clear(batch);
    const llama_token next_tok = llama_vocab_bos(vocab);
    const int32_t idx2 = llama_batch_ext_add_token(batch, 0, next_tok);
    const llama_pos pos2 = n_tok;
    llama_batch_ext_set_pos(batch, idx2, &pos2);
    llama_batch_ext_set_output_logits(batch, idx2, true);

    afr_bridge_set_decision(bridge, 2, 1, AFR_PHASE_ARG_VALUE, AFR_PROV_USER_PROMPT);
    afr_bridge_set_patch(bridge, 24, 1.15f); /* Conservative +15% scaling inside cb_eval */
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        std::fprintf(stderr, "ERROR: llama_process pass 2 failed\n");
    }
    afr_bridge_clear_patch(bridge);
    afr_bridge_clear_decision(bridge);
    llama_batch_ext_free(batch);

    const uint64_t cb_calls = afr_bridge_cb_eval_calls(bridge);
    const uint64_t written = afr_bridge_frames_written(bridge);
    const uint64_t dropped = afr_bridge_frames_dropped(bridge);

    AfrTelemetryFrame frames[128]{};
    const size_t drained = afr_bridge_drain_frames(bridge, frames, 128);

    std::printf(
        "AFR_LLAMA_SMOKE: cb_eval_calls=%llu written=%llu dropped=%llu drained=%zu\n",
        static_cast<unsigned long long>(cb_calls),
        static_cast<unsigned long long>(written),
        static_cast<unsigned long long>(dropped),
        drained
    );
    for (size_t i = 0; i < drained; ++i) {
        if (i < 4 || (frames[i].flags & 1u) != 0 || frames[i].step_id == 2 && frames[i].layer_idx == 24) {
            std::printf(
                "  frame[%zu]: step=%u layer=%u phase=%u top1=%.2f%% margin=%.2f%% mask_delta=%.2f%% norm_share=%.2f%% flags=%u\n",
                i, frames[i].step_id, frames[i].layer_idx, frames[i].phase,
                frames[i].top1_prob_pct, frames[i].runner_up_margin_pct, frames[i].mask_delta_pct,
                frames[i].norm_share_pct, frames[i].flags
            );
        }
    }

    llama_free(ctx);
    afr_bridge_destroy(bridge);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
