# Draft context windows and MoE configuration in the 0.3 series

Carries the `draft-context-and-moe-config` contracts of the 0.1 series into
0.3, except one:

- `TextRunnerDescriptor::prefill_step_tokens` is removed. Intermediate prompt
  checkpoints follow the host's capture plan and `TextSchedulingProfile`.

Still provided, unchanged:

- `TextModelRunner::SetDraftContextHorizon(state, position)` (default no-op).
- `TextSpeculativeConfig::mtp_prime_chunk` and
  `SpeculativeOptions::mtp_prime_chunk` (default 1024; 0 is the serial prime).
- `IDraftBackend::TargetContextWindow()` and `SkipTargetContext(...)`, the
  `keep_context_from` argument of `SpeculativeVerifier::Prime` and
  `ExtendPrompt`, and the per-step `max_draft_tokens` cap.
- `ModelConfig::expert_count`, `expert_used_count`, `expert_ff_length`,
  `expert_shared_ff_length` and `IsMoE()`.

An extension that set `prefill_step_tokens` stops setting it and rebuilds.
