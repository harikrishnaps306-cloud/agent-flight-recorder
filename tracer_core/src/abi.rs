//! Thin `repr(C)` FFI boundary mirroring `hook_bridge/include/afr_abi.h`
//! and a pure-Rust lock-free SPSC ring buffer matching the C++ hot-path layout.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering};

pub const AFR_ABI_VERSION: u32 = 1;
pub const AFR_MAX_TOPK: usize = 8;
pub const AFR_MAX_TARGET_LAYERS: usize = 16;
pub const AFR_DEFAULT_RING_CAPACITY: usize = 4096;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AfrPhase {
    None = 0,
    ToolSelect = 1,
    ArgKey = 2,
    ArgValue = 3,
    Observation = 4,
    FinalAnswer = 5,
}

impl AfrPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            AfrPhase::None => "none",
            AfrPhase::ToolSelect => "tool_select",
            AfrPhase::ArgKey => "arg_key",
            AfrPhase::ArgValue => "arg_value",
            AfrPhase::Observation => "observation",
            AfrPhase::FinalAnswer => "final_answer",
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AfrProvenance {
    Unknown = 0,
    UserPrompt = 1,
    SchemaHint = 2,
    PriorToolOut = 3,
    SystemDirective = 4,
}

impl AfrProvenance {
    pub fn as_str(self) -> &'static str {
        match self {
            AfrProvenance::Unknown => "unknown",
            AfrProvenance::UserPrompt => "user_prompt",
            AfrProvenance::SchemaHint => "schema_hint",
            AfrProvenance::PriorToolOut => "prior_tool_output",
            AfrProvenance::SystemDirective => "system_directive",
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AfrTopKEntry {
    pub token_id: i32,
    pub prob_pct: f32,
}

/// Exact `repr(C)` mirror of C `AfrTelemetryFrame` (128 bytes, zero heap alloc).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AfrTelemetryFrame {
    pub seq: u64,
    pub timestamp_ns: u64,
    pub run_hash: u32,
    pub step_id: u32,
    pub token_idx: u32,
    pub layer_idx: u16,
    pub phase: u8,
    pub provenance: u8,
    pub top1_prob_pct: f32,
    pub runner_up_margin_pct: f32,
    pub mask_delta_pct: f32,
    pub norm_share_pct: f32,
    pub baseline_percentile_pct: f32,
    pub flags: u32,
    pub topk_count: u32,
    pub topk: [AfrTopKEntry; AFR_MAX_TOPK],
}

impl Default for AfrTelemetryFrame {
    fn default() -> Self {
        Self {
            seq: 0,
            timestamp_ns: 0,
            run_hash: 0,
            step_id: 0,
            token_idx: 0,
            layer_idx: 0,
            phase: 0,
            provenance: 0,
            top1_prob_pct: 0.0,
            runner_up_margin_pct: 0.0,
            mask_delta_pct: 0.0,
            norm_share_pct: 0.0,
            baseline_percentile_pct: 50.0,
            flags: 0,
            topk_count: 0,
            topk: [AfrTopKEntry::default(); AFR_MAX_TOPK],
        }
    }
}

pub const FRAME_FLAG_MASK_ACTIVE: u32 = 1 << 0;
pub const FRAME_FLAG_GRAPH_REUSE: u32 = 1 << 1;
pub const FRAME_FLAG_POISON_SPIKE: u32 = 1 << 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AfrBridgeConfig {
    pub abi_version: u32,
    pub ring_capacity: u32,
    pub target_layer_count: u32,
    pub target_layers: [u16; AFR_MAX_TARGET_LAYERS],
    pub enable_mask_delta: u8,
    pub strict_decision_only: u8,
    pub reserved: [u8; 2],
    pub baseline_norm_ref: f32,
    pub run_hash: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AfrBridgeHandleOpaque {
    _private: [u8; 0],
}

#[cfg(feature = "link-hook-bridge")]
extern "C" {
    pub fn afr_bridge_create(cfg: *const AfrBridgeConfig) -> *mut AfrBridgeHandleOpaque;
    pub fn afr_bridge_destroy(handle: *mut AfrBridgeHandleOpaque);
    pub fn afr_bridge_set_decision(
        handle: *mut AfrBridgeHandleOpaque,
        step_id: u32,
        token_idx: u32,
        phase: u8,
        provenance: u8,
    );
    pub fn afr_bridge_clear_decision(handle: *mut AfrBridgeHandleOpaque);
    pub fn afr_bridge_record_logits(
        handle: *mut AfrBridgeHandleOpaque,
        layer_idx: u16,
        raw_logits: *const f32,
        masked_logits: *const f32,
        vocab_size: usize,
        layer_l2_norm: f32,
        is_graph_reuse: u8,
    ) -> i32;
    pub fn afr_bridge_drain_frames(
        handle: *mut AfrBridgeHandleOpaque,
        out_frames: *mut AfrTelemetryFrame,
        max_frames: usize,
    ) -> usize;
    pub fn afr_bridge_frames_written(handle: *const AfrBridgeHandleOpaque) -> u64;
    pub fn afr_bridge_frames_dropped(handle: *const AfrBridgeHandleOpaque) -> u64;
    pub fn afr_bridge_set_patch(
        handle: *mut AfrBridgeHandleOpaque,
        layer_idx: u16,
        scale_factor: f32,
    ) -> i32;
    pub fn afr_bridge_clear_patch(handle: *mut AfrBridgeHandleOpaque);
    pub fn afr_llama_run_prompt(
        handle: *mut AfrBridgeHandleOpaque,
        model_path: *const std::os::raw::c_char,
        prompt: *const std::os::raw::c_char,
        max_tokens: i32,
        n_gpu_layers: i32,
        patch_layer: i32,
        patch_scale: f32,
        out_text: *mut std::os::raw::c_char,
        out_text_cap: usize,
    ) -> i32;
    /// Loads the model and prefills the prompt exactly once, snapshots the KV
    /// cache, then forks a baseline and a patched decode continuation from
    /// that identical snapshot. `out_kv_prefix_reused` is 1 iff both branches
    /// genuinely shared the prefill.
    pub fn afr_llama_run_prompt_compare(
        handle: *mut AfrBridgeHandleOpaque,
        model_path: *const std::os::raw::c_char,
        prompt: *const std::os::raw::c_char,
        max_tokens: i32,
        n_gpu_layers: i32,
        patch_layer: i32,
        patch_scale: f32,
        out_base_text: *mut std::os::raw::c_char,
        out_base_cap: usize,
        out_patched_text: *mut std::os::raw::c_char,
        out_patched_cap: usize,
        out_kv_prefix_reused: *mut u8,
    ) -> i32;
    pub fn afr_llama_run_prompt_pair(
        handle: *mut AfrBridgeHandleOpaque,
        model_path: *const std::os::raw::c_char,
        prompt: *const std::os::raw::c_char,
        max_tokens: i32,
        n_gpu_layers: i32,
        patch_layer: i32,
        patch_scale: f32,
        out_base_text: *mut std::os::raw::c_char,
        out_base_cap: usize,
        out_patch_text: *mut std::os::raw::c_char,
        out_patch_cap: usize,
    ) -> i32;
}

/// Lock-free SPSC ring buffer mirroring `afr::SpscRingBuffer` for in-process
/// Rust simulation, testing, and benchmarking of the exact telemetry hot path.
pub struct SpscRingBuffer {
    capacity: usize,
    mask: usize,
    slots: Vec<UnsafeCell<AfrTelemetryFrame>>,
    head: AtomicU64,
    tail: AtomicU64,
    written: AtomicU64,
    dropped: AtomicU64,
}

unsafe impl Send for SpscRingBuffer {}
unsafe impl Sync for SpscRingBuffer {}

impl SpscRingBuffer {
    pub fn new(requested_capacity: usize) -> Self {
        let cap = requested_capacity.max(16).next_power_of_two();
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(UnsafeCell::new(AfrTelemetryFrame::default()));
        }
        Self {
            capacity: cap,
            mask: cap - 1,
            slots,
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
            written: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        }
    }

    pub fn try_push(&self, frame: AfrTelemetryFrame) -> bool {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if (head - tail) >= self.capacity as u64 {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let idx = (head as usize) & self.mask;
        unsafe {
            *self.slots[idx].get() = frame;
        }
        self.head.store(head + 1, Ordering::Release);
        self.written.fetch_add(1, Ordering::Relaxed);
        true
    }

    pub fn drain(&self, out: &mut Vec<AfrTelemetryFrame>, max_frames: usize) -> usize {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let avail = (head - tail) as usize;
        let count = avail.min(max_frames);
        for i in 0..count {
            let idx = ((tail as usize) + i) & self.mask;
            let frame = unsafe { *self.slots[idx].get() };
            out.push(frame);
        }
        if count > 0 {
            self.tail.store(tail + count as u64, Ordering::Release);
        }
        count
    }

    pub fn written(&self) -> u64 {
        self.written.load(Ordering::Relaxed)
    }

    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// Compact 32-bit FNV-1a hash for `run_id` and `prompt_hash` without external crypto deps.
pub fn fnv1a_32(input: &str) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for b in input.as_bytes() {
        hash ^= *b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

/// Compact 64-bit FNV-1a hex digest for prompt/state hashing.
pub fn fnv1a_64_hex(input: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in input.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Hot-path metric computation identical to `afr_metrics.cpp` (0-100% normalized).
pub fn compute_logit_metrics(
    raw_logits: &[f32],
    masked_logits: Option<&[f32]>,
    layer_l2_norm: f32,
    baseline_norm_ref: f32,
    rolling_hist: &[f32],
) -> (f32, f32, f32, f32, f32, [AfrTopKEntry; AFR_MAX_TOPK], u32) {
    let active = masked_logits.unwrap_or(raw_logits);
    let mut topk = [AfrTopKEntry::default(); AFR_MAX_TOPK];
    let mut top1 = 0.0f32;
    let mut margin = 0.0f32;
    let mut mask_delta = 0.0f32;
    let mut filled = 0usize;

    if !raw_logits.is_empty() && raw_logits.len() == active.len() {
        let max_raw = raw_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let max_act = active.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        let sum_raw: f64 = raw_logits
            .iter()
            .filter(|v| v.is_finite())
            .map(|v| ((*v - max_raw) as f64).exp())
            .sum::<f64>()
            .max(1e-12);
        let sum_act: f64 = active
            .iter()
            .filter(|v| v.is_finite())
            .map(|v| ((*v - max_act) as f64).exp())
            .sum::<f64>()
            .max(1e-12);

        let mut tv_sum = 0.0f64;
        for i in 0..raw_logits.len() {
            let p_raw = if raw_logits[i].is_finite() {
                ((raw_logits[i] - max_raw) as f64).exp() / sum_raw
            } else {
                0.0
            };
            let p_act = if active[i].is_finite() {
                ((active[i] - max_act) as f64).exp() / sum_act
            } else {
                0.0
            };
            if masked_logits.is_some() {
                tv_sum += (p_raw - p_act).abs();
            }
            let pct = (p_act * 100.0) as f32;
            if filled < AFR_MAX_TOPK || pct > topk[AFR_MAX_TOPK - 1].prob_pct {
                let mut pos = if filled < AFR_MAX_TOPK {
                    filled += 1;
                    filled - 1
                } else {
                    AFR_MAX_TOPK - 1
                };
                topk[pos] = AfrTopKEntry {
                    token_id: i as i32,
                    prob_pct: pct,
                };
                while pos > 0 && topk[pos].prob_pct > topk[pos - 1].prob_pct {
                    topk.swap(pos, pos - 1);
                    pos -= 1;
                }
            }
        }
        if filled >= 1 {
            top1 = topk[0].prob_pct;
        }
        margin = if filled >= 2 {
            (topk[0].prob_pct - topk[1].prob_pct).max(0.0)
        } else {
            top1
        };
        if masked_logits.is_some() {
            mask_delta = (50.0 * tv_sum).clamp(0.0, 100.0) as f32;
        }
    }

    let denom = if baseline_norm_ref > 1e-6 {
        baseline_norm_ref
    } else {
        1.0
    };
    let norm_share = ((layer_l2_norm / denom) * 100.0).clamp(0.0, 100.0);

    let percentile = if rolling_hist.is_empty() {
        50.0
    } else {
        let leq = rolling_hist.iter().filter(|&&v| v <= norm_share).count();
        (leq as f32 / rolling_hist.len() as f32) * 100.0
    };

    (top1, margin, mask_delta, norm_share, percentile, topk, filled as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_size_is_128_bytes() {
        assert_eq!(std::mem::size_of::<AfrTelemetryFrame>(), 128);
    }

    #[test]
    fn spsc_push_drain_roundtrip() {
        let rb = SpscRingBuffer::new(16);
        let mut f = AfrTelemetryFrame::default();
        f.seq = 42;
        f.top1_prob_pct = 87.5;
        assert!(rb.try_push(f));
        let mut out = Vec::new();
        assert_eq!(rb.drain(&mut out, 8), 1);
        assert_eq!(out[0].seq, 42);
        assert!((out[0].top1_prob_pct - 87.5).abs() < 1e-4);
    }
}
