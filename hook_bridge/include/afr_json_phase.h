#ifndef AFR_JSON_PHASE_H
#define AFR_JSON_PHASE_H

#include "afr_abi.h"
#include <cstddef>
#include <cstdint>
#include <string>

namespace afr {

/*
 * Incremental structural JSON state machine for classifying decision-token
 * boundaries (`tool_select`, `arg_key`, `arg_value`) without relying on
 * fragile last-character heuristics.
 */
struct JsonPhaseTracker {
    bool in_string = false;
    bool escaped = false;
    int  brace_depth = 0;
    bool expecting_value = false;
    bool seen_arguments_key = false;
    std::string accumulated;

    void feed(const char* piece, size_t len) {
        if (!piece || len == 0) return;
        accumulated.append(piece, len);
        for (size_t i = 0; i < len; ++i) {
            const char ch = piece[i];
            if (escaped) {
                escaped = false;
                continue;
            }
            if (in_string) {
                if (ch == '\\') {
                    escaped = true;
                } else if (ch == '"') {
                    in_string = false;
                }
                continue;
            }
            if (ch == '"') {
                in_string = true;
            } else if (ch == '{') {
                ++brace_depth;
                expecting_value = false;
            } else if (ch == '}') {
                if (brace_depth > 0) --brace_depth;
                expecting_value = false;
            } else if (ch == ':') {
                expecting_value = true;
            } else if (ch == ',') {
                expecting_value = false;
            }
        }
        if (!seen_arguments_key && accumulated.find("\"arguments\"") != std::string::npos) {
            seen_arguments_key = true;
        }
    }

    uint8_t current_phase(int32_t step) const noexcept {
        if (step == 0 || !seen_arguments_key) {
            return AFR_PHASE_TOOL_SELECT;
        }
        if (brace_depth >= 2) {
            return expecting_value ? AFR_PHASE_ARG_VALUE : AFR_PHASE_ARG_KEY;
        }
        return AFR_PHASE_NONE;
    }
};

} /* namespace afr */

#endif /* AFR_JSON_PHASE_H */
