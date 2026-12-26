# Normalized 0–100% Metric Specifications

Every metric emitted by `hook_bridge/` and `tracer_core/` is bounded to `[0, 100]` and tied to an explicit denominator, layer index (`layer_idx`), and baseline run (`run_id` / `baseline_norm_ref`).

| Metric | Formula | Exact Denominator | Layer / Scope | Baseline Reference |
| --- | --- | --- | --- | --- |
| `top1_prob_pct` | $100 \cdot \frac{\exp(z_{\text{top1}} - z_{\max})}{\sum_j \exp(z_j - z_{\max})}$ | Softmax partition function over active (masked if enabled) candidate logits | Targeted `layer_idx` at decision tokens (`tool_select`, `arg_key`, `arg_value`) | Same token's unconstrained/constrained logit window |
| `runner_up_margin_pct` | $100 \cdot \max(0, P(\text{top1}) - P(\text{top2}))$ | Same softmax partition function as `top1_prob_pct` | Targeted `layer_idx` at decision tokens | Same token's candidate distribution |
| `mask_delta_pct` | $100 \cdot \frac{1}{2} \sum_j \left|P_{\text{raw}}(j) - P_{\text{masked}}(j)\right|$ | Total Variation (TV) distance max of `1.0` (factor `0.5`) | Targeted `layer_idx` when grammar/schema mask is active (`flags & 1`) | Unconstrained raw distribution $P_{\text{raw}}$ |
| `norm_share_pct` | $\operatorname{clamp}\left(100 \cdot \frac{\|h_l\|_2}{\text{baseline\_norm\_ref}},\ 0,\ 100\right)$ | `baseline_norm_ref` (recorded in `runs.metadata_json`: `500.0` for `LlamaCppNative`, `18.0` for `MockSim`) | Targeted `layer_idx` output tensor `l_out-<idx>` | Reference run norm stored in `AfrBridgeConfig` |
| `baseline_percentile_pct` | $100 \cdot \frac{|\{v \in H : v \le \text{norm\_share\_pct}\}|}{|H|}$ | Rolling reference window size $|H|$ (up to 256 samples; `50.0` when empty) | Targeted `layer_idx` | Rolling buffer or reference run `run_id` |
| `causal_recovery_pct` | $\operatorname{clamp}\left(100 \cdot \frac{S_{\text{replay}} - S_{\text{base}}}{100 - S_{\text{base}}},\ 0,\ 100\right)$ | Remaining failure headroom `100 - S_base` (`CleanHit`/`StateMutation`=100, `EmptyNoop`=35, `RetryLoop`=20, `SchemaError`/`SuspectedPoisoning`=0) | Step-pinned counterfactual replay at `pinned_step_id` | Unintervened baseline run `source_run_id` |
| `tool_necessity_pct` | Rule-weighted intent alignment score in `[0, 100]` | Maximum intent confidence `100.0` | Pre-action probe prior to tool execution | User prompt verbs vs. `target_tool` |
| `action_risk_pct` | $\operatorname{clamp}(B_{\text{mut}} + U_{\text{unauth}} + 0.25 \cdot \text{poisoning\_spike\_pct},\ 0,\ 100)$ | Maximum risk budget `100.0` (gate blocks mutating tools at `>= 75.0%`) | Pre-action probe prior to tool execution | Mutating-tool policy (`update_entry`) |
| `poisoning_spike_pct` | Injection-marker hit score or provenance shift score in `[0, 100]` | Maximum spike budget `100.0` (spike flag set at `>= 65.0%`) | Cross-turn `prior_observation` -> decision step | Baseline non-poisoned turn distribution |

## Hard Guardrails
- No full multi-layer hidden-state tensors are written to disk on every token.
- `cb_eval` in `hook_bridge/src/afr_cb_eval.cpp` is registered **outside** graph-reuse-only branches so capture never silently stops after pass 1.
- Steering scale is clamped to `±1.5` (`MAX_ABS_STEERING_SCALE`) and every replay runs the clean baseline regression gate.

### Where `mask_delta_pct` is measured

In `LlamaCppNative` mode the schema mask is evaluated at every token where the tool schema leaves a real choice: the tool name, each argument key, and the start of each argument value (every token of it for enumerated values, the opening quote and first content token for strings). A token is allowed if appending it keeps the output a valid prefix of the schema. Tokens that only finish an already determined string are not measured.

Each emitted parameter reports the least certain decision (smallest runner-up margin) within its value, with the mean `mask_delta_pct` over that value's decisions. Inside a free-form string the schema allows any text, so `mask_delta_pct` is 0 there. Defaulted parameters, and calls whose decisions cannot be matched one-to-one with keys, report the call-level summary: the last decision, with the mean `mask_delta_pct` over all decisions.
