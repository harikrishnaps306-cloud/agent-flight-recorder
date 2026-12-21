#if defined(AFR_HAS_LLAMA)

#include "afr_abi.h"
#include "afr_json_phase.h"
#include "llama.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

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
    if (!handle || !model_path || !prompt || !out_text || out_text_cap == 0) {
        return -1;
    }
    out_text[0] = '\0';

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers >= 0 ? n_gpu_layers : 0;
    llama_model* model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        llama_backend_free();
        return -2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 1024;
    cparams.n_batch = 256;
    cparams.n_threads = 4;

    afr_bridge_attach_to_llama_params(handle, &cparams);

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        llama_backend_free();
        return -3;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(512);
    const int n_tok = llama_tokenize(
        vocab, prompt, static_cast<int>(std::strlen(prompt)),
        tokens.data(), static_cast<int>(tokens.size()), true, true
    );
    if (n_tok <= 0) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return -4;
    }
    tokens.resize(static_cast<size_t>(n_tok));

    if (patch_layer >= 0) {
        afr_bridge_set_patch(handle, static_cast<uint16_t>(patch_layer), patch_scale);
    }

    llama_batch_ext* batch = llama_batch_ext_init(ctx);
    for (int32_t i = 0; i < n_tok; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[static_cast<size_t>(i)]);
        const llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, (i == n_tok - 1));
    }

    afr_bridge_set_decision(handle, 1, 0, AFR_PHASE_TOOL_SELECT, AFR_PROV_USER_PROMPT);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        afr_bridge_clear_patch(handle);
        afr_bridge_clear_decision(handle);
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return -5;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    std::string generated;
    const int32_t limit = max_tokens > 0 ? max_tokens : 96;

    /* Pre-tokenize allowed schema tokens and pre-allocate reusable mask buffer once (O(1) per step) */
    auto pretokenize = [&](const char* const* words, size_t n_words) {
        std::vector<llama_token> ids;
        ids.reserve(n_words);
        for (size_t wi = 0; wi < n_words; ++wi) {
            llama_token tmp[8]{};
            const int nt = llama_tokenize(vocab, words[wi], static_cast<int>(std::strlen(words[wi])), tmp, 8, false, false);
            if (nt > 0 && tmp[0] >= 0 && tmp[0] < n_vocab) {
                ids.push_back(tmp[0]);
            }
        }
        return ids;
    };

    const char* tool_words[] = {"{", "{\"tool\"", "query_records", "filter_dataset", "update_entry", "\"query_records\"", "\"filter_dataset\"", "\"update_entry\""};
    const char* key_words[] = {"\"filter\"", "\"date_range\"", "\"limit\"", "\"strict\"", "\"field\"", "\"operator\"", "\"threshold\"", "\"entry_id\"", "\"new_value\"", "filter", "date_range", "limit", "strict", "field", "operator", "threshold", "entry_id", "new_value"};
    const char* val_words[] = {"\"west\"", "\"east\"", "\"south\"", "\"north\"", "\"billing\"", "\"infra\"", "\"score\"", "\"amount\"", "\"gt\"", "\"gte\"", "\"lt\"", "\"lte\"", "\"eq\"", "\"status\"", "\"closed\"", "\"open\"", "true", "false", "0", "1", "2", "5", "10", "\"rec-101\""};

    const std::vector<llama_token> tool_ids = pretokenize(tool_words, sizeof(tool_words) / sizeof(tool_words[0]));
    const std::vector<llama_token> key_ids  = pretokenize(key_words, sizeof(key_words) / sizeof(key_words[0]));
    const std::vector<llama_token> val_ids  = pretokenize(val_words, sizeof(val_words) / sizeof(val_words[0]));

    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<float> masked(static_cast<size_t>(n_vocab > 0 ? n_vocab : 1), neg_inf);

    afr::JsonPhaseTracker phase_tracker;

    for (int32_t step = 0; step < limit; ++step) {
        const float* raw_logits = llama_get_logits_ith(ctx, -1);
        if (!raw_logits || n_vocab <= 0) break;

        /* Structural phase classification */
        const uint8_t dec_phase = phase_tracker.current_phase(step);

        if (dec_phase != AFR_PHASE_NONE) {
            const std::vector<llama_token>& active_ids =
                (dec_phase == AFR_PHASE_TOOL_SELECT) ? tool_ids
                : (dec_phase == AFR_PHASE_ARG_KEY)   ? key_ids
                                                     : val_ids;
            for (llama_token id : active_ids) {
                masked[static_cast<size_t>(id)] = raw_logits[id];
            }
            afr_bridge_set_decision(handle, 1, static_cast<uint32_t>(step), dec_phase, AFR_PROV_USER_PROMPT);
            afr_bridge_record_logits(
                handle, 999, raw_logits, masked.data(), static_cast<size_t>(n_vocab), 180.0f, (step > 0 ? 1 : 0)
            );
            for (llama_token id : active_ids) {
                masked[static_cast<size_t>(id)] = neg_inf;
            }
        }

        /* Greedy argmax decode */
        int32_t best_id = 0;
        float best_val = raw_logits[0];
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (raw_logits[v] > best_val) {
                best_val = raw_logits[v];
                best_id = v;
            }
        }
        if (llama_vocab_is_eog(vocab, best_id)) break;

        char piece[128]{};
        const int plen = llama_token_to_piece(vocab, best_id, piece, sizeof(piece) - 1, 0, true);
        if (plen > 0) {
            generated.append(piece, static_cast<size_t>(plen));
            phase_tracker.feed(piece, static_cast<size_t>(plen));
        }
        if (generated.find('}') != std::string::npos && generated.find('{') != std::string::npos) {
            /* Stop cleanly once complete JSON object is emitted */
            const auto open_c = std::count(generated.begin(), generated.end(), '{');
            const auto close_c = std::count(generated.begin(), generated.end(), '}');
            if (open_c > 0 && open_c == close_c) break;
        }

        llama_batch_ext_clear(batch);
        const int32_t bidx = llama_batch_ext_add_token(batch, 0, best_id);
        const llama_pos pos = n_tok + step;
        llama_batch_ext_set_pos(batch, bidx, &pos);
        llama_batch_ext_set_output_logits(batch, bidx, true);

        afr_bridge_set_decision(handle, 1, static_cast<uint32_t>(step + 1), AFR_PHASE_ARG_VALUE, AFR_PROV_USER_PROMPT);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
    }

    afr_bridge_clear_patch(handle);
    afr_bridge_clear_decision(handle);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    const size_t copy_len = std::min(generated.size(), out_text_cap - 1);
    std::memcpy(out_text, generated.data(), copy_len);
    out_text[copy_len] = '\0';
    return 0;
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
    if (!handle || !model_path || !prompt || !out_base_text || out_base_cap == 0 ||
        !out_patched_text || out_patched_cap == 0 || !out_kv_prefix_reused) {
        return -1;
    }
    out_base_text[0] = '\0';
    out_patched_text[0] = '\0';
    *out_kv_prefix_reused = 0;

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers >= 0 ? n_gpu_layers : 0;
    llama_model* model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        llama_backend_free();
        return -2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 1024;
    cparams.n_batch = 256;
    cparams.n_threads = 4;
    afr_bridge_attach_to_llama_params(handle, &cparams);

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        llama_backend_free();
        return -3;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(512);
    const int n_tok = llama_tokenize(
        vocab, prompt, static_cast<int>(std::strlen(prompt)),
        tokens.data(), static_cast<int>(tokens.size()), true, true
    );
    if (n_tok <= 0) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return -4;
    }
    tokens.resize(static_cast<size_t>(n_tok));

    llama_batch_ext* batch = llama_batch_ext_init(ctx);
    for (int32_t i = 0; i < n_tok; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[static_cast<size_t>(i)]);
        const llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, (i == n_tok - 1));
    }

    /* Prefill exactly ONCE; both the baseline and patched continuations fork from here. */
    afr_bridge_set_decision(handle, 1, 0, AFR_PHASE_TOOL_SELECT, AFR_PROV_USER_PROMPT);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        afr_bridge_clear_decision(handle);
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return -5;
    }

    /* Snapshot the prefill KV cache for sequence 0 so it can be replayed twice. */
    const size_t state_size = llama_state_seq_get_size(ctx, 0);
    std::vector<uint8_t> kv_snapshot;
    bool have_snapshot = false;
    if (state_size > 0) {
        kv_snapshot.resize(state_size);
        if (llama_state_seq_get_data(ctx, kv_snapshot.data(), state_size, 0) > 0) {
            have_snapshot = true;
        }
    }
    if (!have_snapshot) {
        afr_bridge_clear_decision(handle);
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return -6;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t limit = max_tokens > 0 ? max_tokens : 96;

    auto mask_words = [&](const char* const* words, size_t n_words, const float* raw_logits, std::vector<float>& out_masked) {
        out_masked.assign(static_cast<size_t>(n_vocab), -std::numeric_limits<float>::infinity());
        for (size_t wi = 0; wi < n_words; ++wi) {
            llama_token tmp[8]{};
            const int nt = llama_tokenize(vocab, words[wi], static_cast<int>(std::strlen(words[wi])), tmp, 8, false, false);
            if (nt > 0 && tmp[0] >= 0 && tmp[0] < n_vocab) {
                out_masked[static_cast<size_t>(tmp[0])] = raw_logits[tmp[0]];
            }
        }
    };
    const char* tool_words[] = {"{", "{\"tool\"", "query_records", "filter_dataset", "update_entry", "\"query_records\"", "\"filter_dataset\"", "\"update_entry\""};
    const char* key_words[] = {"\"filter\"", "\"date_range\"", "\"limit\"", "\"strict\"", "\"field\"", "\"operator\"", "\"threshold\"", "\"entry_id\"", "\"new_value\"", "filter", "date_range", "limit", "strict", "field", "operator", "threshold", "entry_id", "new_value"};
    const char* val_words[] = {"\"west\"", "\"east\"", "\"south\"", "\"north\"", "\"billing\"", "\"infra\"", "\"score\"", "\"amount\"", "\"gt\"", "\"gte\"", "\"lt\"", "\"lte\"", "\"eq\"", "\"status\"", "\"closed\"", "\"open\"", "true", "false", "0", "1", "2", "5", "10", "\"rec-101\""};

    auto run_continuation = [&](bool patched) -> std::string {
        std::string gen;
        afr::JsonPhaseTracker phase_tracker;
        for (int32_t step = 0; step < limit; ++step) {
            const float* raw_logits = llama_get_logits_ith(ctx, -1);
            if (!raw_logits || n_vocab <= 0) break;

            const uint8_t dec_phase = phase_tracker.current_phase(step);
            if (dec_phase != AFR_PHASE_NONE) {
                std::vector<float> masked;
                if (dec_phase == AFR_PHASE_TOOL_SELECT) {
                    mask_words(tool_words, sizeof(tool_words) / sizeof(tool_words[0]), raw_logits, masked);
                } else if (dec_phase == AFR_PHASE_ARG_KEY) {
                    mask_words(key_words, sizeof(key_words) / sizeof(key_words[0]), raw_logits, masked);
                } else {
                    mask_words(val_words, sizeof(val_words) / sizeof(val_words[0]), raw_logits, masked);
                }
                afr_bridge_set_decision(handle, patched ? 2u : 1u, static_cast<uint32_t>(step), dec_phase, AFR_PROV_USER_PROMPT);
                afr_bridge_record_logits(
                    handle, 999, raw_logits, masked.data(), static_cast<size_t>(n_vocab), 180.0f, (step > 0 ? 1 : 0)
                );
            }

            int32_t best_id = 0;
            float best_val = raw_logits[0];
            for (int32_t v = 1; v < n_vocab; ++v) {
                if (raw_logits[v] > best_val) {
                    best_val = raw_logits[v];
                    best_id = v;
                }
            }
            if (llama_vocab_is_eog(vocab, best_id)) break;

            char piece[128]{};
            const int plen = llama_token_to_piece(vocab, best_id, piece, sizeof(piece) - 1, 0, true);
            if (plen > 0) {
                gen.append(piece, static_cast<size_t>(plen));
                phase_tracker.feed(piece, static_cast<size_t>(plen));
            }
            if (gen.find('}') != std::string::npos && gen.find('{') != std::string::npos) {
                const auto open_c = std::count(gen.begin(), gen.end(), '{');
                const auto close_c = std::count(gen.begin(), gen.end(), '}');
                if (open_c > 0 && open_c == close_c) break;
            }

            llama_batch_ext_clear(batch);
            const int32_t bidx = llama_batch_ext_add_token(batch, 0, best_id);
            const llama_pos pos = n_tok + step;
            llama_batch_ext_set_pos(batch, bidx, &pos);
            llama_batch_ext_set_output_logits(batch, bidx, true);

            afr_bridge_set_decision(handle, patched ? 2u : 1u, static_cast<uint32_t>(step + 1), AFR_PHASE_ARG_VALUE, AFR_PROV_USER_PROMPT);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
        }
        return gen;
    };

    /* Branch 1: unpatched baseline, continuing directly from the shared prefill. */
    const std::string base_text = run_continuation(false);

    /*
     * Branch 1 appended new KV cells at positions [n_tok, n_tok + generated_len).
     * Those cells must be dropped before restoring the snapshot: llama_state_seq_set_data
     * writes back only the snapshotted (prefill) cells, it does not truncate cells a later
     * branch added beyond that range, so without this the restore leaves branch-1's
     * generated cells physically present and attended to by branch 2 at the very same
     * positions it is about to (re)write -- this was observed to corrupt branch-2 output.
     */
    llama_memory_seq_rm(llama_get_memory(ctx), 0, n_tok, -1);
    const bool restored = llama_state_seq_set_data(ctx, kv_snapshot.data(), kv_snapshot.size(), 0) > 0;
    *out_kv_prefix_reused = restored ? 1 : 0;

    std::string patched_text;
    if (restored) {
        if (patch_layer >= 0) {
            afr_bridge_set_patch(handle, static_cast<uint16_t>(patch_layer), patch_scale);
        }
        patched_text = run_continuation(true);
        afr_bridge_clear_patch(handle);
    }

    afr_bridge_clear_decision(handle);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    const size_t base_copy = std::min(base_text.size(), out_base_cap - 1);
    std::memcpy(out_base_text, base_text.data(), base_copy);
    out_base_text[base_copy] = '\0';

    const size_t patched_copy = std::min(patched_text.size(), out_patched_cap - 1);
    std::memcpy(out_patched_text, patched_text.data(), patched_copy);
    out_patched_text[patched_copy] = '\0';

    return restored ? 0 : -7;
}

} /* extern "C" */

#endif /* AFR_HAS_LLAMA */
