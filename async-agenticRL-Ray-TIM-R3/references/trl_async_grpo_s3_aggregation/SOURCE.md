# Source

Copied unchanged from https://github.com/huggingface/trl/tree/main/examples/async_grpo_s3_aggregation
at commit d2e3f00f1d5de68b0a8aad083fc5162c9d68d360 (2026-12-30). Licensed Apache-2.0 by The HuggingFace Team
(see the headers in each file).

Kept here as the reference for the `trl_async_grpo.enable` backend in
`specs/01-trainable-subagents-role-grpo.md` (§5): a multi-agent team episode as one AsyncGRPOTrainer
rollout (`TeamRolloutLoop(AsyncRolloutLoop).generate_one`), one training row per agent, and a team advantage
(`compute_advantages`, `TeamTrainer`). It is not imported by `coda/`.
