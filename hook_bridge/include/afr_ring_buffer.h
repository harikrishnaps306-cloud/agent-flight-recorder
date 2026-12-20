#ifndef AFR_RING_BUFFER_H
#define AFR_RING_BUFFER_H

#include "afr_abi.h"
#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

namespace afr {

/*
 * Lock-free, zero-copy Single-Producer Single-Consumer (SPSC) ring buffer.
 * - Producer: C/C++ ggml cb_eval / logit hook thread
 * - Consumer: Rust tracer_core telemetry drain thread
 *
 * Uses acquire/release memory ordering with cache-line padded head/tail
 * indices to prevent false sharing. Drops newest frame if full (never blocks
 * inference).
 */
class SpscRingBuffer {
public:
    explicit SpscRingBuffer(uint32_t capacity_pow2)
        : capacity_(normalize_capacity(capacity_pow2)),
          mask_(capacity_ - 1u),
          slots_(capacity_) {}

    uint32_t capacity() const noexcept { return capacity_; }

    /* Producer: write one fixed-size frame. Returns false if full. */
    bool try_push(const AfrTelemetryFrame& frame) noexcept {
        const uint64_t head = head_.load(std::memory_order_relaxed);
        const uint64_t tail = tail_.load(std::memory_order_acquire);
        if ((head - tail) >= capacity_) {
            dropped_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        slots_[head & mask_] = frame;
        head_.store(head + 1u, std::memory_order_release);
        written_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    /* Consumer: drain up to max_frames into out_frames. */
    size_t drain(AfrTelemetryFrame* out_frames, size_t max_frames) noexcept {
        if (!out_frames || max_frames == 0) return 0;
        const uint64_t tail = tail_.load(std::memory_order_relaxed);
        const uint64_t head = head_.load(std::memory_order_acquire);
        const uint64_t available = head - tail;
        const size_t count = static_cast<size_t>(
            available < max_frames ? available : max_frames
        );
        for (size_t i = 0; i < count; ++i) {
            out_frames[i] = slots_[(tail + i) & mask_];
        }
        if (count > 0) {
            tail_.store(tail + count, std::memory_order_release);
        }
        return count;
    }

    uint64_t written() const noexcept { return written_.load(std::memory_order_relaxed); }
    uint64_t dropped() const noexcept { return dropped_.load(std::memory_order_relaxed); }

private:
    static uint32_t normalize_capacity(uint32_t cap) noexcept {
        if (cap < 16u) return 16u;
        uint32_t p = 1u;
        while (p < cap && p < (1u << 20)) p <<= 1u;
        return p;
    }

    uint32_t capacity_;
    uint32_t mask_;
    std::vector<AfrTelemetryFrame> slots_;

    alignas(64) std::atomic<uint64_t> head_{0};
    alignas(64) std::atomic<uint64_t> tail_{0};
    alignas(64) std::atomic<uint64_t> written_{0};
    alignas(64) std::atomic<uint64_t> dropped_{0};
};

} /* namespace afr */

#endif /* AFR_RING_BUFFER_H */
