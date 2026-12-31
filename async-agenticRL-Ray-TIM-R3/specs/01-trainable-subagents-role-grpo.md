# Codex task: train the subagents too (planner + workers, `role_grpo`, optional TRL AsyncGRPO backend)

You are working in the LoongSage repository (package `coda/`), an agentic RL framework built on Ray, Megatron-Core and SGLang. Agents talk to the framework only through a per-trajectory router URL: `{router}/{trajectory_id}/{attempt_id}/v1/chat/completions` (also `/v1/responses` and `/v1/messages`). The router rewrites every request into SGLang's token-in/token-out `/generate` and records tokens, logprobs, loss masks, weight versions and (with R3) routed experts into a `Trajectory`.

Today a planner agent can already spawn subagents through that same URL by sending the header `request_kind: collab_spawn`, but nothing the subagents generate is trained. Your job is to make subagent turns trainable, add a role-aware advantage estimator, build a planner/worker task that exercises it, add an optional backend flag that runs the same task through TRL's `AsyncGRPOTrainer`, and run the comparison.

Read before writing any code:

- `docs/en/agentflow-framework.md` (router, segments, `collab_spawn`, training alignment, §2.3 and §4)
- `docs/en/custom-agent.md`, `docs/en/custom-reward.md`, `docs/en/custom-algorithm.md`
- `coda/agentflow/trajectory_store.py` (`Segment`, `Trajectory`, `TrajectoryGroup.segment_count`; read the long docstring example)
- `coda/agentflow/router/parser.py`: `build_turn_input` (case 3 at about line 686), `update_trajectory` (about line 972), `_append_triplet` (about line 1408)
- `coda/agentflow/router/parser_middleware.py` (how `request_kind` is read from headers)
- `coda/agentflow/agent_flow.py`: `_prepare_attempt_template`, `_post_process_reward`, the snapshot/clone code near line 829
- `coda/data_factory/data_processor.py`: `put_dp_shards_to_ray` (line 117), the single place where a trajectory becomes training rows
- `coda/algorithms/advantage.py` (`grpo_advantage`, `_group_normalize`) and `coda/algorithms/registry.py`
- `coda/agentflow/agent/gsm8k/gsm8k_agent.py`, `coda/reward/functions/gsm8k.py`, `coda/agentflow/agent/base_agent.py`, `coda/reward/reward.py`
- `conf/default.yaml`, `conf/qwen3_4b/dapo_h800_1node.yaml`, `docs/en/fully-async-mode.md`
- `references/trl_async_grpo_s3_aggregation/` (TRL's multi-agent AsyncGRPO team example, for the `trl_async_grpo.enable` backend in §5)
- Tests to keep green: `tests/ut/agentflow/test_parser.py`, `test_router.py`, `test_agent_flow.py`, `tests/ut/algorithms/test_advantage.py`, `tests/ut/data_factory/`

## 1. Current behaviour you are changing (verified in the code)

1. `build_turn_input` case 3: a request with `request_kind == "collab_spawn"` is tokenized and sent to SGLang, and a `TurnInputContext(is_subagent_placeholder=True, delta_prompt_ids=[])` is returned.
2. `_append_triplet` then appends an empty `Segment(origin="subagent", trainable=False, token_start == token_end)` and returns. The subagent's response tokens and logprobs are discarded.
3. `update_trajectory` returns early for placeholders: no `chat_completions` entry, no weight-version bookkeeping, no R3 experts.
4. Every `collab_spawn` request opens a new placeholder. Follow-up turns of the same subagent are not linked to each other.
5. `put_dp_shards_to_ray` skips `trainable=False` segments and slices each trainable segment out of the trajectory's flat arrays (`tokens[ts:te]`, `loss_masks[ls:le]`, and so on).
6. The flat arrays are append-only and the mainline relies on that: a continuation turn's `token_start` is the active segment's `token_start` and its `token_end` is `len(trajectory.tokens)`. You cannot interleave subagent tokens into the same flat arrays without corrupting mainline spans.
7. `grpo_advantage` deduplicates rows to their trajectory and broadcasts one scalar per trajectory to every row. `_group_normalize` asserts that every prompt group has the same size.
8. `Segment.reward: float | None` already exists and is documented as reserved ("None = inherit trajectory.reward").
9. The OpenAI adapter maps `x-openai-subagent` to `collab_spawn`, and the Anthropic adapter maps `x-claude-code-agent-id` to `collab_spawn`. Black-box agents (Codex, Claude Code, OpenCode) therefore reach case 3 without sending any agent id of our own.

## 2. Design (required)

### 2.1 Config flags (add to `conf/default.yaml` with comments)

```yaml
agentflow:
  subagent:
    trainable: false          # false = today's behaviour, byte-for-byte (placeholders only)
    match_unlabelled: prefix  # prefix|new: how a collab_spawn request without x-coda-agent-id finds its branch
    max_branches_per_trajectory: 64

algorithm:
  advantage_estimator: grpo   # add role_grpo as a valid value
  role_grpo:
    team_weight: 0.5          # r_row = team_weight * team_reward + (1 - team_weight) * own_reward
    planner_norm: group_zscore    # none|group_mean|group_zscore, over the planner rows of one prompt group
    worker_norm: group_zscore     # same, over all worker rows of one prompt group (sizes vary)
    min_group_size_for_std: 2

trl_async_grpo:
  enable: false               # run this experiment through trl.AsyncGRPOTrainer instead of Ray + Megatron
  # every other key is passed to trl.AsyncGRPOConfig; see §5
```

With `agentflow.subagent.trainable: false`, behaviour must be identical to today. Existing tests must pass without changes.

### 2.2 Data model: per-branch storage

Add a branch store to `Trajectory` so that subagent tokens never touch the mainline flat arrays:

```python
class BranchData(PydanticModel):
    agent_id: str                      # from x-coda-agent-id, or "anon-{n}" for unlabelled black-box subagents
    role: str = "worker"               # from x-coda-agent-role; default "worker"
    tokens: list[int]
    loss_masks: list[int]              # response space, same semantics as Trajectory.loss_masks
    rollout_log_probs: list[float]
    rollout_weight_versions: list[int]
    token_rewards: list[float]
    rollout_routed_experts: torch.Tensor | None = None   # same layout as Trajectory's (R3)
    chat_completions: list[dict]

class Trajectory(...):
    branches: dict[int, BranchData] = {}   # key = segment_id of the subagent Segment that owns the branch
```

- A subagent `Segment` keeps its `segment_id`, `parent_segment_id`, `origin="subagent"` and `depth`. When `trainable=True`, its `token_start/token_end/logprob_start/logprob_end` index into `trajectory.branches[segment_id]`, not into the mainline arrays. Document this in the `Segment` docstring.
- A branch can span several turns of the same subagent (incremental tokenization, like mainline case 2). If the branch's own history stops being a prefix (the subagent compacted its context), open a new subagent segment with a new branch whose `parent_segment_id` is the old branch's segment.
- Pydantic serialization, `model_dump`, Ray pickling, the trajectory dump (`agentflow.dump_trajectory_path`) and the snapshot/clone path in `agent_flow.py` (around line 829, which handles `rollout_routed_experts`) must all carry branches. Clone branch tensors the same way.
- Choose a different shape if it is clearly better (for example a separate child `Trajectory` per branch). If you do, explain why in the PR description, and keep three invariants: mainline spans are unchanged, one training row per trainable segment, and branch tokens are exactly the tokens SGLang served.

### 2.3 Router and parser changes

Two new request headers. Normalize them in `parser_middleware.py` the same way `request_kind` is normalized:

- `x-coda-agent-id`: stable id of a subagent within one trajectory attempt (for example `worker-0`)
- `x-coda-agent-role`: `planner` or `worker` (free-form string, used as the advantage group key)

In `build_turn_input`, when `request_kind == "collab_spawn"` and `agentflow.subagent.trainable` is true:

1. **Find the branch.** If `x-coda-agent-id` is present, use the branch with that id. If it is absent and `match_unlabelled == "prefix"`, pick the branch whose token history is the longest exact prefix of this request's tokenized messages. Otherwise, or if nothing matches, open a new branch with `agent_id = f"anon-{n}"`.
2. **Tokenize.** For a new branch, fully tokenize the messages; this is the branch's prompt, with `loss_mask = 0` positions in response space only after the first turn, exactly as the mainline does. For an existing branch, tokenize incrementally against that branch's history with the same prefix logic as mainline case 2, including think-trimming when `enable_thinking and not accumulate_reasoning`.
3. **Leave the mainline alone.** Do not change `trajectory.active_segment_id`. Mainline turns between subagent turns must continue exactly as today.
4. **Concurrency.** `parser_middleware.py` holds a per-trajectory lock that serializes concurrent requests of one trajectory. Parallel workers of one planner therefore serialize on that lock. That is correct, but it kills parallelism. Make the lock per `(trajectory, branch)` for subagent requests, and keep one lock for the mainline. Make sure TrajectoryStore writes stay consistent; `TrajectoryStore.update` currently replaces the whole trajectory object, so two branches must not overwrite each other's updates. Add a test with 8 concurrent workers.
5. **Store everything.** `update_trajectory` and `_append_triplet` must write response ids, logprobs, weight versions and (when R3 is on) routed experts into the branch. Update `start/end_rollout_weight_version` from subagent turns too. Store the branch's `chat_completions`.
6. **Bound the branch count.** Enforce `max_branches_per_trajectory` and fail the attempt with a clear error if it is exceeded.

R3: storing branch routed experts is required if it falls out naturally from reusing the mainline code. Otherwise, reject `trainer.use_rollout_routing_replay=true` together with `agentflow.subagent.trainable=true` in `Trainer._validate_config` with a clear message. Qwen3-4B is dense, so this experiment does not need R3.

Partial rollout: `_prepare_attempt_template` zeroes `loss_masks` of already-generated tokens when `mask_offpolicy_in_partial_rollout` is on, and validates array lengths. Apply both to every branch.

Abort and retry: a failed attempt discards its branches with the attempt. `release_session` and `abort_session` already work per attempt and need no change.

### 2.4 Rewards

- Extend `coda.reward.reward.Reward` with `agent_rewards: dict[str, float] = {}`, keyed by `agent_id`, so a reward function can score each worker. `final_reward` stays the team reward.
- In `_post_process_reward`, write `Segment.reward` for every trainable subagent segment from `agent_rewards[branch.agent_id]` when present; leave it as `None` otherwise. Put that reward at the last response position of the branch's `token_rewards`, mirroring how the mainline gets `final_reward`.
- `is_correct` stays a trajectory (team) property.

### 2.5 Training rows (`put_dp_shards_to_ray`)

- For a trainable subagent segment, slice from `trajectory.branches[seg.segment_id]` instead of the mainline arrays. Mainline segments are sliced exactly as today.
- Add per-row fields to the shard and carry them through to the `RolloutBatch` the advantage function receives: `segment_role` (`"planner"` for root/compact segments, `branch.role` for subagent segments), `segment_reward` (float or None), `agent_id`.
- `dp_local_traj_idx` keeps its meaning: every row of one trajectory, including its branch rows, gets the same dense index.
- `TrajectoryGroup.segment_count` already counts trainable segments, so DP load balancing picks up branch rows automatically. Verify that `split_traj_group_by_dp` and mini-batch splitting still hold when the number of rows per trajectory varies; with workers it does. If mini-batches are counted in trajectories, document it; if they are counted in rows, make sure the `(B × N) % M` validation still makes sense, and fix or document it.

### 2.6 `role_grpo` advantage

Register it in `coda/algorithms/advantage.py` with `@register_advantage("role_grpo")` and the same signature as `grpo_advantage`.

For every row:

- `team = trajectory reward` (deduplicated through `dp_local_traj_idx`, as `grpo_advantage` does)
- `own = segment_reward if segment_reward is not None else team`
- `r_row = team_weight * team + (1 - team_weight) * own`

Normalization:

- **Planner rows:** deduplicate to one scalar per trajectory (a trajectory may have several mainline segments after compaction), then normalize over the planner scalars of the same `prompt_id` with `planner_norm`, and broadcast back to every planner row of that trajectory.
- **Worker rows:** group by `(prompt_id, role)` and normalize each row with `worker_norm`. Group sizes vary, so write a variable-size normalizer and do not reuse `_group_normalize`, which asserts equal sizes. With fewer than `min_group_size_for_std` rows, or a std of 0, fall back to mean-centring.

Then broadcast each row's scalar over its response tokens exactly like `grpo_advantage`, so the return shape is `(list[Tensor(response_len)], same)`. Respect `use_masked_whiten` through the existing `compute_advantages_and_returns`.

Add these metrics, returned from the estimator or computed in `_advantage_metrics`:

- `adv/planner_mean`, `adv/worker_mean`, `adv/worker_rows_per_traj`
- `reward/team_mean`, `reward/worker_own_mean`
- `adv/zero_std_groups_frac`, split by role

Unit tests (CPU-only, in `tests/ut/algorithms/test_advantage.py`):

- `team_weight=1` with no workers equals `grpo` exactly.
- With variable worker counts per trajectory, the output is finite and its shape is correct.
- Role groups are isolated: changing worker rewards does not change planner advantages.
- The std=0 fallback works.

### 2.7 The planner/worker task ("army" task)

Build a task that cannot be solved without delegation and is cheap and verifiable on Qwen3-4B. Use bundled GSM8K:

- **Data builder:** `coda/custom/army_gsm8k/build_data.py`. It reads the GSM8K parquet, packs K=3 random questions (seeded) into one prompt row with `label = [answer_1, answer_2, answer_3]`, and writes jsonl. Reuse `coda/custom/countdown/pre_process.py` as the pattern for a registered pre-processor if one is needed.
- **Agent:** `coda/custom/army_gsm8k/agent.py`, `@register_agent("army_planner")`. It runs these steps:
  1. **Plan turn (mainline).** Ask the model to split the prompt into sub-tasks in a fixed JSON format. If parsing fails, fall back to splitting on question markers and record `plan_valid=False` in the reward context.
  2. **Spawn workers.** For each sub-task, run a worker coroutine concurrently with `asyncio.gather`. Each worker posts to the same `self.router_url` with headers `request_kind: collab_spawn`, `x-coda-agent-id: worker-{i}` and `x-coda-agent-role: worker`. It runs up to `max_worker_turns` turns (for example one solve turn plus one self-check turn) and must end with `\boxed{...}`.
  3. **Aggregate turn (mainline).** Give the planner the workers' final answers and ask for the three answers in order.
- Use `BaseAgent.call_llm` for mainline calls and add a `headers=` parameter to it, or a small helper, for worker calls. Do not bypass the router.
- **Reward:** `coda/custom/army_gsm8k/reward.py`, `@register_reward("army_gsm8k")`.
  - `final_reward` = fraction of the planner's final answers that are correct, plus `all_correct_bonus` (default 0.5) if all three are.
  - `agent_rewards[worker-i]` = 1.0 if worker i's boxed answer matches its own sub-question's answer, else 0.0.
  - Use the existing GSM8K answer extraction and comparison in `coda/reward/functions/gsm8k.py`.
  - Put `plan_valid`, `num_workers` and per-worker correctness into `extra_info`.
- **Config:** `conf/army/qwen3_4b_planner_workers.yaml`, derived from `conf/qwen3_4b/dapo_h800_1node.yaml`, with `num_trajectories_per_prompt: 8`, `num_prompts_per_step: 32` (reduce if memory forces it) and `enable_thinking: false` to keep turns short. Add two variants:
  - `..._colocated.yaml`: 8 GPUs shared by training and rollout.
  - `..._async_4x4.yaml`: `colocate=false`, `fully_async.enable=true`, `stale_steps: 1`, 4 training GPUs and 4 rollout GPUs, IS correction on (token, clip, 0.5/2.0).

## 3. Tests (CPU-only unless marked)

Use `tests/ut/agentflow/fake_tokenizers.py` and the existing router and parser test fixtures.

1. `subagent.trainable=false` is identical to today: run the existing suites unchanged.
2. Parser, labelled branches: interleave mainline and two workers (main, w0, w1, w0, main) and assert:
   - mainline `tokens`, `loss_masks` and spans are identical to a run without the workers;
   - each branch's tokens equal the exact `input_ids` + `response_ids` sent and received;
   - `len(logprobs) == len(response_ids)` holds per branch.
3. Parser, unlabelled `collab_spawn` with `match_unlabelled=prefix`: a follow-up turn lands on the right branch; a non-prefix request opens a new branch.
4. Concurrency: 8 workers in parallel through the router test client; all branches are complete and no updates are lost.
5. `put_dp_shards_to_ray`: the row count equals trainable segments, branch rows are sliced from branch arrays, and `segment_role`, `segment_reward` and `dp_local_traj_idx` are correct.
6. Partial rollout: resume with `mask_offpolicy_in_partial_rollout=true` zeroes old branch response masks.
7. `role_grpo` unit tests (§2.6).
8. End-to-end on a GPU, marked `@pytest.mark.gpu` or done as a documented manual run: run `army_planner` for 2 steps on `qwen3_0_6b` with the single-GPU countdown-style config and check that the training logs show worker rows (`adv/worker_rows_per_traj > 0`).

## 4. Experiment

On 8× H100 80 GB (one Modal container; Modal allows at most 8 GPUs per container), Qwen3-4B, the army GSM8K task, 200 steps, the same seed and data order for every run:

| Run | `subagent.trainable` | `advantage_estimator` | Backend |
| --- | --- | --- | --- |
| A, main agent only | false | grpo | LoongSage |
| B, all agents, shared reward | true | grpo | LoongSage |
| C, all agents, role-aware | true | role_grpo (`team_weight` 0.5) | LoongSage |
| D, TRL baseline | n/a | TRL group advantage | `trl_async_grpo.enable=true` |

Run A, B and C in the 4×4 fully-async layout. If time allows, repeat C colocated to show the layout effect.

Report:

- the curves: team success (`is_correct` rate), mean `final_reward`, per-worker accuracy, plan validity rate, `adv/*`, `train/is_approx_k3_kl`, `perf/wait_ratio`, tokens/s, and wall-clock per step;
- a results table at steps 100 and 200;
- a short written analysis of whether training the workers helps the team, and whether the role-aware advantage beats the shared reward.

Put the plotting script in `tools/army/plot.py`; it reads exported metrics (MLflow or W&B, or a local JSONL sink if you add one).

## 5. The `trl_async_grpo.enable` flag (TRL AsyncGRPO backend)

Goal: the same task (dataset, planner/worker agent logic, team reward) trained by `trl.AsyncGRPOTrainer` as an external baseline. It uses vLLM + FSDP2 instead of SGLang + Megatron.

Reference implementation: `references/trl_async_grpo_s3_aggregation/` in this repository, an unchanged copy of TRL's multi-agent team example (`examples/async_grpo_s3_aggregation`) taken from TRL `main` at commit `d2e3f00` (2026-12-30); see its `SOURCE.md`. Read `README.md`, `async_grpo_s3_aggregation.py` (`TeamRolloutLoop`, `TeamTrainer`) and `harness/team.py` before writing the backend, and model `RouterRolloutLoop` on `TeamRolloutLoop`. That copy may use APIs newer than the latest TRL release; pin a TRL version (a release, or that commit) whose `AsyncRolloutLoop`, `Rollout` and `TurnRecord` match it, and record the pin in `pyproject.toml`. Do not import from `references/`; it is reading material only.

Facts to build on. They are taken from TRL v1.20 (`docs/source/async_grpo_trainer.md`) and the reference copy above; verify them against the TRL version you install and pin it:

- `from trl import AsyncGRPOConfig, AsyncGRPOTrainer` and `from trl.trainer.async_grpo_trainer import AsyncRolloutLoop, Rollout, TurnRecord`
- Generation always runs on a separate `vllm serve` with `--weight-transfer-config '{"backend": "nccl"}'` and `--logprobs-mode processed_logprobs`. There is no colocate mode.
- A subclass of `AsyncRolloutLoop` overrides `generate_one(prompt, tools, group_id)` and returns `Rollout(completion, completion_ids, turns=[TurnRecord(prompt_ids, output_ids, output_log_probs), ...], reward)`. It samples with `await self.generate_one_turn(prompt_ids)`. A trainer subclass sets `loop_cls`.
- Each agent's turns chain into one training row. Advantages are group-standardized per rollout (one team = one rollout), and `compute_advantages(group)` can be overridden. Key config fields: `num_generations`, `max_staleness`, `weight_sync_steps`, `max_concurrent_rollouts`, `vllm_importance_sampling_clip_min/max`, `score_centering`.
- It needs `transformers>=5.2.0` and FSDP2. DeepSpeed and context/sequence parallelism are not supported.

Implementation:

- **Entry point.** In `coda/controller/trainer.py:main()`, after config load and before any Ray or Megatron initialization: if `config.trl_async_grpo.enable`, call `coda.integrations.trl_async_grpo.run(config)` and return. The import is lazy, so the base package must import fine without `trl` or `vllm` installed.
- **Package** `coda/integrations/trl_async_grpo/`:
  - `config.py` maps LoongSage config to `AsyncGRPOConfig`: `hf_model_path`, `num_trajectories_per_prompt → num_generations`, `trainer.temperature`, `max_response_len_per_trajectory`, lr and optimizer, `fully_async.stale_steps → max_staleness` (rounded up, minimum 1), and IS bounds. Pass any other key under `trl_async_grpo` through verbatim.
  - `rollout_loop.py` defines `RouterRolloutLoop(AsyncRolloutLoop)`. It keeps the "agents talk only to a per-trajectory URL" contract: start a small in-process OpenAI-compatible shim (FastAPI or aiohttp on 127.0.0.1) with the same path shape `/{trajectory_id}/{attempt_id}/v1/chat/completions` and the same `request_kind`, `x-coda-agent-id` and `x-coda-agent-role` headers. Run the shim on its own background thread with its own asyncio event loop, as AgentFlow does for its Router, and pass each sampling request to the rollout loop's event loop with `asyncio.run_coroutine_threadsafe`, so the agent's blocking HTTP calls can never deadlock the loop that serves them. The shim tokenizes with the same chat template, calls `self.generate_one_turn(prompt_ids)`, keeps per-agent token histories (append-only, no re-rendering), and builds `TurnRecord`s per agent. `generate_one` runs the unmodified `army_planner` agent against the shim and returns one `Rollout` per team, with `reward = final_reward`.
  - `run.py` builds the dataset (conversational format required) and starts the trainer. It documents the launch: `vllm serve` on 4 GPUs (check how the installed TRL/vLLM expect multi-GPU serving, data parallel or TP) and the trainer on 4 GPUs via `accelerate launch` with FSDP2.
- **Role-aware advantage in TRL.** TRL computes one advantage per rollout (the team). Implement `compute_advantages` so every agent row of a team gets the team advantage. Per-worker credit (`role_grpo`) is only possible if the installed TRL lets you give different advantages to different rows of one rollout; check the `Rollout`, `TurnRecord` and collator code. If it does, implement it behind `trl_async_grpo.role_aware: true`; if not, document the limitation in `run.py`'s docstring and in the results.
- **Validation.** Reject `trl_async_grpo.enable` together with `colocate=true`, `fully_async.enable=true`, `trainer.use_rollout_routing_replay=true` or more than one data source, with clear errors.
- **Dependencies.** Add an optional extra in `pyproject.toml`, `trl = ["trl==<pinned>", "vllm==<pinned>", "kernels"]`, and keep it out of the base dependencies. The LoongSage image pins SGLang and Megatron and may conflict with vLLM and transformers 5.x, so build a separate Modal image for this backend.
- **Tests:** a CPU unit test for the config mapping and the validation errors; a CPU test of the shim with a fake `generate_one_turn` that checks per-agent `TurnRecord`s are exact token slices; and a GPU smoke test (manual) with Qwen3-0.6B for 5 steps.

## 6. Execution environment (Modal)

- **GPU limit.** Up to 8 GPUs in one container (H100 80 GB). Do not try to spread Ray across containers. Use any spare GPU only for a separate Modal function, if one is needed.
- **Images.** For the LoongSage runs, start from the published image (`Image.from_registry("loongsage/loongsage:<tag>")`; read the tag from `examples/deploy.yaml` or the README). Our SGLang build has repo patches (`docker/patch/`), so do not `pip install sglang` yourself. The TRL backend gets its own image.
- **Launcher.** If `modal/loongsage_app.py` does not exist, create it. It mounts the repo, starts a single-node Ray head inside the container (see `examples/start_ray_cluster.sh`), runs `python -m coda.controller.trainer --config-name ...` with overrides, and writes checkpoints, logs and trajectory dumps to a `modal.Volume`.
- **Smoke tests first.** Run Qwen3-0.6B on 1 GPU before you spend 8-GPU hours.

## 7. Constraints

- Keep each change small and in the files named above; no unrelated refactors. Follow the existing code style (pydantic models, `Registry` decorators, logging style).
- Default config behaviour must not change. Every new flag defaults to the old behaviour.
- Never re-tokenize text that the model already generated. Branch tokens must be exactly what SGLang served (TITO).
- Do not fabricate results. If a run fails or you cannot run it, say so, and include the error and what you tried.
- If something in this spec contradicts the code you read, trust the code, follow it, and list the discrepancy in your report.

## 8. Deliverables and report

1. Code, configs and tests as above, with all existing unit tests passing (`pytest tests/ut -q`). Paste the summary line.
2. `docs/en/trainable-subagents.md`: the design, flags, header contract, a worked token-level example with one mainline and two branches, and the TRL backend section.
3. Experiment outputs: plots, the results table and the analysis, as `docs/en/trainable-subagents-results.md`.
4. A final report listing what you changed (file by file), the test results, the GPU runs actually completed, deviations from this spec and why, and open problems.
