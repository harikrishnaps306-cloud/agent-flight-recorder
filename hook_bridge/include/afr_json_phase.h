#ifndef AFR_JSON_PHASE_H
#define AFR_JSON_PHASE_H

#include "afr_abi.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace afr {

/*
 * Incremental structural JSON state machine for classifying decision-token
 * boundaries (`tool_select`, `arg_key`, `arg_value`) without relying on
 * fragile last-character heuristics.
 *
 * It also tracks the current *slot*: the text emitted since the last structural
 * character, i.e. the partially written key or value. That is what lets the schema
 * mask be evaluated exactly where the model is choosing a tool, key or value, and
 * not on tokens that merely finish a string already committed to.
 */
struct JsonPhaseTracker {
    bool in_string = false;
    bool escaped = false;
    int  brace_depth = 0;
    bool opened = false;
    bool expecting_value = false;
    bool seen_arguments_key = false;
    std::string slot; /* text of the current key/value so far, leading whitespace dropped */
    std::string key;  /* most recent key, quotes included */
    std::string tool; /* selected tool, quotes included */

    void feed(const char* piece, size_t len) {
        if (!piece) return;
        for (size_t i = 0; i < len; ++i) {
            const char ch = piece[i];
            if (in_string) {
                slot.push_back(ch);
                if (escaped) {
                    escaped = false;
                } else if (ch == '\\') {
                    escaped = true;
                } else if (ch == '"') {
                    in_string = false;
                    if (!expecting_value && slot == "\"arguments\"") seen_arguments_key = true;
                }
                continue;
            }
            switch (ch) {
                case '"':
                    in_string = true;
                    slot.push_back(ch);
                    break;
                case '{':
                    ++brace_depth;
                    opened = true;
                    expecting_value = false;
                    slot.clear();
                    break;
                case '}':
                case ',':
                    if (brace_depth == 1 && expecting_value && key == "\"tool\"") tool = slot;
                    if (ch == '}' && brace_depth > 0) --brace_depth;
                    expecting_value = false;
                    slot.clear();
                    break;
                case ':':
                    key = slot;
                    expecting_value = true;
                    slot.clear();
                    break;
                case ' ': case '\t': case '\r': case '\n':
                    break;
                default:
                    slot.push_back(ch);
            }
        }
    }

    /* True once the outermost object has been closed. */
    bool complete() const noexcept { return opened && brace_depth == 0; }

    uint8_t current_phase(int32_t step) const noexcept {
        if (step == 0 || !seen_arguments_key) {
            return AFR_PHASE_TOOL_SELECT;
        }
        if (brace_depth >= 2) {
            return static_cast<uint8_t>(expecting_value ? AFR_PHASE_ARG_VALUE : AFR_PHASE_ARG_KEY);
        }
        return AFR_PHASE_NONE;
    }
};

/* What the tool schema permits at the tracker's current slot. */
struct SlotConstraint {
    std::vector<const char*> literals; /* slot must become one of these ... */
    const char* first_chars = nullptr; /* ... or, for free-form values, start with one of these */
    std::string slot;

    /* True when the next token is a real choice the schema constrains. */
    bool is_decision() const {
        /* An opening quote settles only the type. Tokenizers often merge it with the colon
         * (`":"`), so the content after it is the first real choice of a string value. */
        if (first_chars) return slot.empty() || slot == "\"";
        for (const char* lit : literals) {
            if (std::strlen(lit) > slot.size() && std::strncmp(lit, slot.c_str(), slot.size()) == 0) return true;
        }
        return false;
    }

    /* Would appending `piece` keep the output schema-valid? Pure whitespace is valid
     * between JSON tokens, but not inside a partially written literal. */
    bool allows(const std::string& piece) const {
        if (first_chars && !slot.empty()) return !piece.empty(); /* inside a free-form string */
        size_t b = 0;
        if (slot.empty()) {
            while (b < piece.size() && std::strchr(" \t\r\n", piece[b]) && piece[b] != '\0') ++b;
            if (b == piece.size()) return !piece.empty();
        }
        if (b == piece.size()) return false;
        if (first_chars) return piece[b] != '\0' && std::strchr(first_chars, piece[b]) != nullptr;

        const size_t add = piece.size() - b;
        for (const char* lit : literals) {
            const size_t len = std::strlen(lit);
            if (len <= slot.size() || std::strncmp(lit, slot.c_str(), slot.size()) != 0) continue;
            const size_t rest = len - slot.size();
            const size_t cmp = rest < add ? rest : add;
            if (std::strncmp(lit + slot.size(), piece.data() + b, cmp) == 0) return true;
        }
        return false;
    }
};

inline SlotConstraint slot_constraint(const JsonPhaseTracker& t) {
    SlotConstraint c;
    c.slot = t.slot;
    if (t.brace_depth == 0) {
        c.literals = {"{"};
    } else if (t.brace_depth == 1) {
        if (!t.expecting_value) c.literals = {"\"tool\"", "\"arguments\""};
        else if (t.key == "\"tool\"") c.literals = {"\"query_records\"", "\"filter_dataset\"", "\"update_entry\""};
        else c.literals = {"{"};
    } else if (!t.expecting_value) {
        if (t.tool == "\"query_records\"") c.literals = {"\"filter\"", "\"date_range\"", "\"limit\"", "\"strict\""};
        else if (t.tool == "\"filter_dataset\"") c.literals = {"\"field\"", "\"operator\"", "\"threshold\""};
        else if (t.tool == "\"update_entry\"") c.literals = {"\"entry_id\"", "\"field\"", "\"new_value\""};
        else c.literals = {"\"filter\"", "\"date_range\"", "\"limit\"", "\"strict\"", "\"field\"",
                           "\"operator\"", "\"threshold\"", "\"entry_id\"", "\"new_value\""};
    } else if (t.key == "\"strict\"") {
        c.literals = {"true", "false"};
    } else if (t.key == "\"operator\"") {
        c.literals = {"\"gt\"", "\"gte\"", "\"lt\"", "\"lte\"", "\"eq\""};
    } else if (t.key == "\"field\"" && t.tool == "\"filter_dataset\"") {
        c.literals = {"\"score\"", "\"amount\""};
    } else if (t.key == "\"field\"") {
        c.literals = {"\"status\"", "\"region\"", "\"category\"", "\"score\"", "\"amount\""};
    } else if (t.key == "\"limit\"" || t.key == "\"threshold\"") {
        c.first_chars = "-0123456789";
    } else if (t.key == "\"new_value\"") {
        c.first_chars = "\"-0123456789";
    } else {
        c.first_chars = "\"";
    }
    return c;
}

} /* namespace afr */

#endif /* AFR_JSON_PHASE_H */
