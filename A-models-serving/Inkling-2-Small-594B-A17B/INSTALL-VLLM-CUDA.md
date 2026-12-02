# Installing vLLM 0.35.0+ with the right CUDA build

Inkling 2 Small needs vLLM 0.35.0 or newer. Until 0.35.0 is released, that
means the nightly build from vLLM's main branch.

Source: [vLLM GPU installation, "Install the latest code"](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/#install-the-latest-code)
(NVIDIA CUDA tab, latest developer preview docs, read 2026-12-02).

## Which CUDA version

| vLLM build | CUDA | Wheel variant |
|---|---|---|
| Nightly (main branch, needed for Inkling until 0.35.0 ships) | **13.2** | `cu132`, the default under `https://wheels.vllm.ai/nightly` |
| Releases on PyPI (0.33.0 and later, so 0.35.0 too) | **13.0** | `cu130` |
| Last CUDA 12 release (0.32.0, too old for Inkling) | 12.9 | `cu129` |

- The nightly default is set by `VLLM_MAIN_CUDA_VERSION` and is currently 13.2.
  The `cu129` and `cu130` nightly subdirectories get no new builds.
- Starting with 0.33.0, releases publish only `cu130` CUDA wheels. CUDA 12 is not an
  option for vLLM 0.35.0+.
- Blackwell GPUs (B200, GB200, B300) need PyTorch wheels built for CUDA 12.8 or
  newer, so both 13.x builds work.
- The NVIDIA driver must support the CUDA version of the build: 13.2 for
  nightly. The docs page does not give a minimum driver number, so run
  `nvidia-smi` and check the "CUDA Version" it reports.

## Requirements

- OS: Linux. Windows is not supported natively; use WSL.
- Python: 3.11 to 3.14.
- GPU: compute capability 7.5 or higher (T4, RTX 20xx, A100, L4, H100, B200, ...).

## Install the latest code (nightly, CUDA 13.2)

vLLM publishes wheels for every commit on main since v0.5.3 at
`https://wheels.vllm.ai/nightly`. Other variants are at
`https://wheels.vllm.ai/nightly/<variant>`.

Use uv:

```bash
uv pip install -U vllm \
    --torch-backend=auto \
    --extra-index-url https://wheels.vllm.ai/nightly # add variant subdirectory here if needed
```

`--torch-backend=auto` picks the PyTorch CUDA build from the installed driver.
On a machine without a GPU, such as Modal's image builder, set it explicitly
(`--torch-backend=cu132`). If uv rejects the option, run `uv self update`.

### A specific commit

Pin a commit instead of taking whatever nightly is current:

```bash
export VLLM_COMMIT=72d9c316d3f6ede485146fe5aabd4e61dbc59069 # use full commit hash from the main branch
uv pip install vllm \
    --torch-backend=auto \
    --extra-index-url https://wheels.vllm.ai/${VLLM_COMMIT} # add variant subdirectory here if needed
```

### pip

pip is not supported with the nightly index: it mixes indices and picks the
highest version it finds. To use pip anyway, install a full wheel URL. The docs'
example is below; the commit and filename change with every build, so copy the
current one from the index:

```bash
pip install -U https://wheels.vllm.ai/2f3f441f84bd5b35ec8aa9fcfffb540f107da8a7/vllm-0.23.1rc1.dev901%2Bg2f3f441f8-cp38-abi3-manylinux_2_28_x86_64.whl # current nightly build (the filename will change!)
pip install -U https://wheels.vllm.ai/${VLLM_COMMIT}/vllm-0.23.1rc1.dev901%2Bg2f3f441f8-cp38-abi3-manylinux_2_28_x86_64.whl # from specific commit
```

## Once 0.35.0 is released (CUDA 13.0)

The default release wheels are CUDA 13.0:

```bash
uv pip install vllm --torch-backend=auto
vllm download-kernels
```

With pip:

```bash
# Install vLLM with CUDA 13.0.
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu130
vllm download-kernels
```

To choose the CUDA variant of a release explicitly (the variants are listed at
`https://wheels.vllm.ai/<version>/`):

```bash
# Install vLLM with a specific CUDA version (e.g., 13.0).
export VLLM_VERSION=$(curl -s https://pypi.org/pypi/vllm/json | jq -r .info.version)
export CUDA_VARIANT=cu130 # see https://wheels.vllm.ai/${VLLM_VERSION}/ for the variants of a release
uv pip install "vllm==${VLLM_VERSION}" \
    --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/${CUDA_VARIANT}" \
    --torch-backend=${CUDA_VARIANT}
```

For Inkling, pin `VLLM_VERSION=0.35.0` (or later) rather than reading it from
PyPI.

`vllm download-kernels` installs FlashInfer's precompiled kernels. Run it again
after every install or upgrade.

## How this folder uses it

The recipes in `recipes/` do not pip-install vLLM. They start from the official
`vllm/vllm-openai:nightly` image, which already contains a matching CUDA 13.2
build, PyTorch and kernels. `serve.py` can also build from pip instead: remove
`base_image` and keep `vllm_version: nightly`. It then installs the nightly
wheel from `https://wheels.vllm.ai/nightly` using the recipe's `torch_backend`.
Set that to `cu132`, because Modal builds images without a GPU and `auto` has
no driver to detect. When 0.35.0 ships, switch the recipes to
`vllm_version: "0.35.0"` and `base_image: vllm/vllm-openai:v0.35.0` (CUDA 13.0).
