<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/airdiffusion-logo-dark-bg.png">
    <img src="docs/images/airdiffusion-logo-light-bg.png" alt="AirDiffusion" width="360">
  </picture>
</p>

Run **full-precision** image models (Qwen-Image, FLUX, Z-Image, Stable Diffusion 3.5 and other
diffusers models) on ordinary PCs with small GPUs and little RAM. **No GGUF, no quantization, no
cloud.** The original bf16 weights are used unchanged, and everything runs on your own computer.

![The airdiffusion web UI](docs/images/ui-dark.png)

<sub>The local web UI. The pictures in the screenshot are placeholder illustrations, not model output.</sub>

> **Disclaimer.** airdiffusion is provided "as is", without any warranty. The authors and
> contributors are not responsible for how you use it, for the images you create with it, or for how
> any model is used. Every model has its own license and usage terms, set by its publisher: read
> them and follow them. See [DISCLAIMER.md](DISCLAIMER.md).

---

## What it does

Big image models need more GPU memory than most PCs have. The usual workarounds shrink the model
(GGUF, fp8, NF4), which lowers quality. airdiffusion keeps the model as it is and streams it
instead, like [AirLLM](https://github.com/lyogavin/airllm) does for language models:

- The model is split into its transformer blocks. Each block lives in the fastest place it fits:
  **VRAM first, then RAM, then your SSD**. The next blocks load in the background while the current
  one computes.
- Works with Hugging Face model repos, local model folders, and single `.safetensors` files (for
  example ComfyUI's `qwen_image_bf16.safetensors`), which are read in place without converting them.
- A **local web UI**: pick a model, write a prompt, add reference images (several at once, with a
  **+** tile to add more, drag and drop, or paste), and watch each denoising step.
- Also a command line, a Python API and ComfyUI nodes.
- **Private by design.** Prompts and images never leave your PC. The network is only used to
  download model weights when you ask for a model, and can be switched off completely.

## Quick start (Windows)

1. Install **Python 3.12 (64-bit)** from [python.org](https://www.python.org/downloads/). In the
   installer, tick **"Add python.exe to PATH"**.
2. NVIDIA GPU: update the driver from [nvidia.com](https://www.nvidia.com/Download/index.aspx).
3. Download this project (**Code → Download ZIP**, or a release) and extract it to a folder on a
   drive with plenty of free space, for example `C:\airdiffusion`.
4. Double-click **`install.bat`**. It creates a private Python environment in the folder, installs
   the right PyTorch for your GPU, then airdiffusion and its libraries (10 to 30 minutes).
5. Double-click **`run-ui.bat`**. Your browser opens the app. Keep the black console window open.
6. Pick a model, press **Load model** (the first time, its weights download), write a prompt and
   press **Generate**. Images are saved in the `outputs` folder.

**Linux / macOS:** run `./install.sh`, then `./run-ui.sh`.

The full step-by-step guide, including manual installation, is in [docs/INSTALL.md](docs/INSTALL.md).

## Requirements

| | Minimum | Comfortable |
|---|---|---|
| OS | Windows 10/11 64-bit, Linux, macOS 13+ (Apple Silicon) | Windows 11 or Linux |
| GPU | none (CPU works, very slowly), or any NVIDIA GPU with 4 GB | NVIDIA RTX with 8 to 16 GB |
| RAM | 8 GB | 32 GB or more (more RAM means less reading from the SSD) |
| Disk | an SSD with free space for the model (20 to 110 GB per model) | NVMe SSD |
| Python | 3.10 | 3.12 |

AMD GPUs work on Linux (ROCm), Intel Arc GPUs on Windows and Linux (XPU), Apple Silicon on macOS (MPS).

**Software dependencies** (installed for you by the installers): PyTorch, diffusers ≥ 0.41,
transformers ≥ 5.17, accelerate, huggingface_hub, safetensors, sentencepiece, protobuf, numpy,
psutil and Pillow. See [requirements.txt](requirements.txt) and [docs/INSTALL.md](docs/INSTALL.md#dependencies).

## Documentation

| Guide | What is in it |
|---|---|
| [Installation](docs/INSTALL.md) | Windows, Linux and macOS step by step, manual install, updating, uninstalling, install problems |
| [User guide](docs/USER_GUIDE.md) | Getting models, the web UI, editing with reference images, the command line, Python, ComfyUI, troubleshooting |
| [Settings](docs/SETTINGS.md) | Every setting explained, recommended values per model, memory options, command line options, environment variables |
| [Models and licenses](docs/MODELS.md) | Known models, their licenses and download sizes, gated models, single-file checkpoints |
| [Disclaimer](DISCLAIMER.md) | No warranty, your responsibilities, model licenses |
| [Security](SECURITY.md) | How the local web UI is protected, how to report a problem |
| [Changes](CHANGES.md) | Release notes |

## Speed, honestly

Image quality never changes: the same weights and the same math are used. Speed depends on how much
of the model fits in VRAM and RAM:

- **The whole model fits in VRAM + RAM:** after the first step nothing more is read from disk, and
  you get close to normal GPU speed.
- **Less RAM:** the rest is read from the SSD on every step. A step then takes about
  *(GB read from disk) ÷ (SSD speed)*: 30 GB from a 3 GB/s NVMe drive is about 10 s per step.
  A SATA SSD is about 6× slower, a hard disk much slower.
- For models that run a prompt pass and a negative-prompt pass per step (the Qwen-Image family),
  airdiffusion batches the two passes while streaming, so each block is read once per step instead
  of twice. On low-RAM PCs that nearly halves the time.

`python -m airdiffusion plan <model>` shows where every block of a model would live on your PC, with
an estimate, before you download anything.

## How it works

- **Meta-device model + hooks.** The real diffusers/transformers class is built without memory.
  Hooks bind a block's weights just before it runs and release them right after.
- **Three tiers.** Blocks go to VRAM first, then page-locked RAM, then the SSD. The planner spreads
  disk-resident blocks out so reads hide behind compute.
- **Background reads.** Disk reads run on worker threads; copies to the GPU run on their own CUDA
  stream. Blocks are read unbuffered straight into page-locked memory when the model is larger than
  the OS file cache, which keeps the CPU out of the way.
- **Measured memory.** After the first step the real activation peak is known: spare VRAM is filled
  with more blocks, or blocks move out if VRAM was tight. A watchdog gives RAM back to other programs.
- **Recovers instead of crashing.** Out of VRAM in the middle of a step, cached blocks move to RAM and
  the same step continues. A failed disk read is retried once. Free disk space is checked before a
  download starts.
- **Single files without conversion.** diffusers' own conversion code runs on shape-only tensors, and
  every converted weight is traced back to its bytes in the original file.

More detail: [docs/USER_GUIDE.md](docs/USER_GUIDE.md#how-airdiffusion-works).

## Security and privacy

- Generation runs entirely on your PC; telemetry of the Hugging Face libraries is switched off.
- The web UI listens on `127.0.0.1` only and needs a random per-session token, so other computers
  and other websites cannot use it. Do not expose it to a network.
- Only `.safetensors` weights are loaded. Pickle files (`.bin`, `.pt`, `.ckpt`), which can run code,
  are never loaded, and model configs may only name diffusers/transformers classes (no remote code).
- Set `HF_HUB_OFFLINE=1` to forbid all network access once your models are downloaded.

## How it is tested

About 470 automated tests run without a GPU: the streaming scheduler against a simulated
asynchronous GPU, the disk reader, the planner, single-file tracing, the web UI, and the
PyTorch-facing layer against a numpy-based stand-in for PyTorch (streamed results must match normal
results bit for bit). Real GPUs, drivers and library versions differ, so
**`python -m airdiffusion selftest`** checks the engine on your own hardware in a few minutes.
Please run it once after installing, and include its output when you report a problem.

Run the tests yourself: `pip install -e ".[test]"` then `python -m pytest`.

## Contributing

Bug reports and pull requests are welcome. Please include the output of `python -m airdiffusion
doctor` and `python -m airdiffusion selftest`, and never include private images or access tokens.

## Acknowledgments

- The block-streaming idea comes from [AirLLM](https://github.com/lyogavin/airllm).
- Built on [PyTorch](https://pytorch.org), [diffusers](https://github.com/huggingface/diffusers),
  [transformers](https://github.com/huggingface/transformers),
  [huggingface_hub](https://github.com/huggingface/huggingface_hub) and
  [safetensors](https://github.com/huggingface/safetensors).
- The models belong to their publishers (see [docs/MODELS.md](docs/MODELS.md)).

Qwen, FLUX, Stable Diffusion, Z-Image and other model names are trademarks or names of their
respective owners. airdiffusion is an independent project and is not affiliated with or endorsed by
any model publisher.

## License

The airdiffusion source code is released under the [MIT License](LICENSE). Model weights are **not**
part of this project. You download them from their publishers, and they come under their own
licenses, which may restrict commercial use or require you to accept terms first.
