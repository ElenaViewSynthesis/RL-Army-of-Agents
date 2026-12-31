# LoongSage on Modal

Two pieces that let LoongSage run without a Kubernetes cluster:

- **`coda/custom/modal_sandbox.py`**, a `@register_sandbox("modal")` backend. Every agent trajectory gets its own [Modal Sandbox](https://modal.com/docs/guide/sandbox), created from the trajectory's `metadata["docker_image"]`. It is selected with `data_source.sandbox.type: modal`.
- **`loongsage_modal.py`**, a launcher that runs the trainer in a single Modal container with 1 to 8 GPUs. The trainer's own `ray.init()` starts Ray inside that container.

## Layout

```
your machine                         Modal
─────────────                        ─────────────────────────────────────────────
modal run loongsage_modal.py  ──▶    train container (H100:N, N ≤ 8)
  mounts coda/ and conf/               Ray (driver, Megatron trainer, SGLang engines,
                                         AgentFlow router, agent workers)
                                       /vol  ◀── loongsage-data volume
                                         models/ datasets/ runs/<run>/
                                       agent workers ──Sandbox.create/exec──▶  sandbox per trajectory
                                                                               (app loongsage-sandboxes,
                                                                                tag loongsage.sandbox/run-id)
```

- **One container.** Modal caps a container at 8 GPUs. Spreading one Ray cluster over several containers would need cross-container networking, so the launcher keeps each run in one container. Put anything that needs more GPUs (a judge, a teacher) in a separate Modal function.
- **Local code wins.** `coda/` and `conf/` are mounted at `/root/LoongSage` and put first on `PYTHONPATH`, ahead of the image's own copy, so local edits run without rebuilding the image. The launcher checks this before it starts training.
- **Sandbox credentials.** Inside the container, the Modal client authenticates as the container. The Ray actors inherit that environment, so agent workers can create sandboxes with no token.
- **Cleanup.** Every sandbox is tagged with the trainer's run id. The trainer's exit-time sweep (`delete_all`) terminates all of them, and `sandbox_lifetime_seconds` caps any sandbox that outlives a crashed trainer.

## Quick start

Install Modal and authenticate once:

```bash
pip install modal && modal setup
```

Check the sandbox backend against your account. It runs on CPU only, takes about a minute and costs less than a cent. It needs an environment that can import `coda`, via `pip install -e ".[ci]" modal`:

```bash
python examples/modal/sandbox_smoke.py
```

Smoke-test training with Qwen3-0.6B on Countdown, on 1 GPU, for 20 steps:

```bash
modal run examples/modal/loongsage_modal.py::download --preset countdown
modal run --detach examples/modal/loongsage_modal.py::main --preset countdown
```

Run mini-swe-agent on R2E-Gym with Modal sandboxes, on 2 GPUs (`conf/modal/mini_swe_qwen3_4b_2gpu.yaml`). Each step runs 4 prompts × 10 trajectories:

```bash
modal run examples/modal/loongsage_modal.py::download --preset mini-swe
modal run --detach examples/modal/loongsage_modal.py::main --preset mini-swe
```

Run any other config:

```bash
modal run --detach examples/modal/loongsage_modal.py::main \
    --config qwen3_4b/dapo_h800_1node --gpus 8 --gpu-type H100 \
    --overrides "hf_model_path=/vol/models/Qwen3-4B data_source.dataset.prompt_data_path=/vol/datasets/DAPO-Math-17k-unique"
```

Each run writes to `runs/<run-name>/` on the `loongsage-data` volume: `trainer.log`, `checkpoints/` and `log/trajectories/`. Fetch them with `modal volume get loongsage-data runs/<run-name>/trainer.log .`. The launcher commits the volume every 15 minutes, so checkpoints survive a preempted container.

To attach a Hugging Face token or W&B key, create Modal secrets and name them when you launch:

```bash
LOONGSAGE_MODAL_SECRETS=huggingface,wandb modal run --detach examples/modal/loongsage_modal.py::main --preset countdown
```

## How many GPUs

Qwen3-4B fits on a single 80 GB H100. In colocated mode (`colocate: true`), rollout and training take turns on the same GPU, and each frees its memory while the other runs. The estimates below use Qwen3-4B's published shape: about 4B parameters, 36 layers, 8 KV heads of dimension 128, and a 152k-token vocabulary. They have not been measured on this stack.

| Phase | What's on the GPU | Approx. size |
|---|---|---|
| Training | bf16 weights | ~8 GB |
| | fp32 gradients | ~16 GB |
| | fp32 master weights + Adam state | ~48 GB, but on the CPU (`optimizer_cpu_offload: true`) |
| | Activations (full recompute, micro-batch 1, 16k tokens) | a few GB, plus up to ~10 GB for fp32 logits over the vocabulary |
| | **Total** | **~35–40 GB** |
| Rollout | SGLang weights | ~8 GB |
| | KV cache (~147 KB per token, at `mem_fraction_static: 0.7`) | ~48 GB, about 320k tokens: ~20 trajectories at the full 16k length, more since most are shorter |

More GPUs buy speed, not fit: more SGLang engines can hold more trajectories in flight, and training steps finish sooner. For agentic tasks like mini-swe that matters less than it looks. Much of each step is spent waiting for commands in the sandboxes (up to `command_exec_timeout_seconds` per tool call), and the GPU sits idle during that time.

The mini-swe config uses 2 GPUs. Its two SGLang engines hold ~640k tokens of KV cache, enough for all 40 trajectories of a step at the full 16k length. Training runs as TP1 with data parallelism over both GPUs. To scale up, pass `--gpus N` and set `rollout.num_gpus_per_node` and `trainer.num_gpus_per_node` to `N`. Keep `num_prompts_per_step` divisible by `dp_size × num_mini_batch`; the trainer checks this at startup.

## Sandbox config

| Field | Default | Meaning |
|---|---|---|
| `app_name` | `loongsage-sandboxes` | Modal app the sandboxes are grouped under. It is created if missing. |
| `environment_name` | profile default | Modal environment. |
| `working_dir` | `/testbed` | Default directory for each command. |
| `command_exec_timeout_seconds` | `120` | Time budget for one tool call. A timed-out call returns its partial output with exit code 124. |
| `sandbox_creation_timeout_seconds` | `600` | Time budget for the readiness probe after Modal schedules the sandbox. |
| `sandbox_lifetime_seconds` | `21600` | Hard cap on a sandbox's life. Modal's maximum is 24h. |
| `idle_timeout_seconds` | none | Terminate a sandbox after this long with no command. |
| `cpu`, `memory_mb` | `2`, `4096` | Resources per sandbox. |
| `region`, `cloud`, `block_network` | none, none, `false` | Passed to `Sandbox.create`. |
| `secrets` | `[]` | Modal secret names injected into every sandbox. |
| `registry_secret` | none | Modal secret holding `REGISTRY_USERNAME` and `REGISTRY_PASSWORD`, for private images. |
| `env` | `{}` | Extra environment variables. |
| `post_create_commands` | `[]` | Shell commands run once after the sandbox is up. |
| `max_concurrency` | `0` | AgentFlow's cap on sandboxes in use for this data source (`0` means no cap). |

## How execution maps onto Modal

- **One command.** A command runs as `sandbox.exec("bash", "-c", wrapper)`. The wrapper changes into the working directory and runs the command under GNU `timeout`, the same as the docker and k8s backends. The Modal-side exec deadline is set 10s later, so the in-sandbox `timeout` fires first and the agent still gets the partial output.
- **Cancellation.** A Modal exec cannot be killed from the client. Instead, the wrapper records the command's PID, and when an attempt is cancelled, a second exec sends that PID a `SIGTERM`. `ExecutionCancelled` is raised once the command has stopped. The docker backend only kills its local `docker exec` client, so this goes further.
- **Retries and cleanup.** `Sandbox.create` is retried with backoff on rate-limit and connection errors. Any other error raises `SandboxError`, and if the readiness probe fails the sandbox is terminated. `delete()` treats an already-gone sandbox as success.
