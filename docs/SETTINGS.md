# Settings reference

- [The most important settings](#the-most-important-settings)
- [Generation settings](#generation-settings)
- [Recommended settings per model](#recommended-settings-per-model)
- [Precision](#precision)
- [Memory options](#memory-options)
- [Command line](#command-line)
- [Environment variables](#environment-variables)
- [The web UI server](#the-web-ui-server)

---

## The most important settings

If you change nothing else, know these:

1. **Leave Steps, Guidance and True CFG empty** to get each model's recommended values (shown in
   grey in the fields). Turbo / schnell models are tuned for their few steps.
2. **Size drives time and VRAM.** Start at about 1 megapixel (e.g. 1024 × 1024 or 1376 × 768).
3. **Seed:** empty means random. Use a fixed seed (or **Reuse seed**) to repeat or fine-tune an image.
4. **Precision: Automatic.** Switch to **fp32** only if images come out black on older NVIDIA cards
   (GTX 10xx/16xx, RTX 20xx).
5. **Memory options: Auto.** If you get out-of-memory errors, raise **VRAM kept free** (for example
   by 1 to 2 GB). If your PC becomes sluggish, raise **RAM kept free**. Load the model again after
   changing them.
6. **Keep the model loaded** and put models on an NVMe SSD; more RAM makes everything faster.

---

## Generation settings

| Web UI | Command line | Default | What it does |
|---|---|---|---|
| Prompt | `-p`, `--prompt` | (required) | What to make, or what to change in the reference images. |
| Negative prompt | `-n`, `--negative-prompt` | the model's default | What to avoid. Only shown for models that use it. |
| Reference images | `--image FILE` (repeat for several) | none | Images to edit or combine (models that take images). Up to 10 in the web UI. |
| Width, Height | `--width`, `--height` | the model's size (Auto) | Rounded to the multiple the model needs (16, or 32 for Qwen-Image 2.1). 256 to 4096. |
| Resolution | (use width/height) | from the model | Used by the shape buttons: about 1, 1.8 or 4 megapixels. |
| Steps | `--steps` | the model's recommended steps | More steps can add detail, up to a point; time grows linearly. |
| Images | `--count` | 1 | How many images in a row, with seeds seed, seed+1, ... (1 to 16 in the web UI). |
| Seed | `--seed` | web UI: random; command line: 0 | The same seed and settings give the same image on the same setup. |
| Guidance | `--guidance` | the model's default | `guidance_scale`: how strongly the prompt is followed (FLUX: distilled guidance). |
| True CFG scale | `--true-cfg` | the model's default | `true_cfg_scale` of the Qwen-Image family: real classifier-free guidance with the negative prompt. |
| (none) | `--frames`, `--fps` | model default, 16 | For video pipelines. |
| (none) | `--extra KEY=JSON` | none | Any other pipeline argument, e.g. `--extra max_sequence_length=512`. |

The values you leave empty are filled from the model's preset (see below), then from the pipeline's
own defaults.

---

## Recommended settings per model

These are the presets airdiffusion uses when you leave a field empty. They follow the model
publishers' examples; check each model card for the latest advice.

| Model | Steps | Guidance | True CFG | Default size | Reference images |
|---|---|---|---|---|---|
| `Qwen/Qwen-Image-2.1` | 40 | (none) | (none) | 1024 × 1024 (the model card uses up to 2048 × 2048) | optional, up to 10 |
| `Qwen/Qwen-Image-2.1-Turbo` | 8 | (none) | (none) | 1024 × 1024 | optional, up to 10 |
| `Qwen/Qwen-Image-2512` | 50 | (none) | 4.0 | 1328 × 1328 | not used |
| `Qwen/Qwen-Image` | 50 | (none) | 4.0 | 1328 × 1328 | not used |
| `Qwen/Qwen-Image-Edit-2511` | 40 | 1.0 | 4.0 | from the input image | 1 to 3 recommended |
| `Qwen/Qwen-Image-Edit-2509` | 40 | 1.0 | 4.0 | from the input image | 1 to 3 recommended |
| `Qwen/Qwen-Image-Edit` | 50 | (none) | 4.0 | from the input image | exactly 1 |
| `black-forest-labs/FLUX.1-dev` | 50 | 3.5 | (none) | 1024 × 1024 | not used |
| `black-forest-labs/FLUX.1-Krea-dev` | 28 | 4.5 | (none) | 1024 × 1024 | not used |
| `black-forest-labs/FLUX.1-schnell` | 4 | 0.0 | (none) | 1024 × 1024 | not used |
| `black-forest-labs/FLUX.2-dev` | 50 | 4.0 | (none) | 1024 × 1024 | optional |
| `Tongyi-MAI/Z-Image-Turbo` | 9 | 0.0 | (none) | 1024 × 1024 | not used |
| `stabilityai/stable-diffusion-3.5-large` | 28 | 3.5 | (none) | 1024 × 1024 | not used |

`python -m airdiffusion presets` prints the same list with notes and licenses. Any other diffusers
model works too; it then uses its pipeline's own defaults.

---

## Precision

| Choice | When to use it |
|---|---|
| **Automatic** (default) | bf16 on GPUs that support it (NVIDIA RTX 30xx and newer, recent AMD and Intel GPUs, Apple Silicon, CPU); fp16 on older NVIDIA cards. Right for almost everyone. |
| bf16 | The format most models are published in. Same as Automatic on modern GPUs. |
| fp16 | Older NVIDIA GPUs without bf16. Some models can overflow in fp16 and give black or noisy images. |
| fp32 | Exact but needs twice the memory and twice the disk reads, so it is slower. Use it when fp16 gives black images on GTX 10xx/16xx or RTX 20xx cards. |

The weights on disk are never changed; precision is only how they are computed. Precision applies
when you load the model.

---

## Memory options

All four are **Auto** by default, and Auto is the right choice unless you have a problem. They apply
the next time you load a model (web UI: Model options; command line: the flags in brackets).

| Option | Auto value | What it does | When to change it |
|---|---|---|---|
| **VRAM kept free** (`--vram-reserve GB`) | 20% of VRAM, between 0.75 and 3 GB, then measured on the first step | VRAM left for the computation itself (activations). Blocks are cached in the rest. | Raise it (e.g. +1 to 2 GB) after an out-of-memory error, for very large images, or when another program (a game, a video player) uses the GPU. |
| **RAM kept free** (`--ram-reserve GB`) | 20% of RAM, between 2.5 and 6 GB | RAM left for Windows and your other programs. | Raise it if the PC becomes sluggish or starts swapping while generating. |
| **VRAM limit** (`--vram-budget GB`) | as much as fits | The most VRAM used for cached blocks. | Lower it to leave VRAM for other GPU programs. |
| **RAM limit** (`--ram-budget GB`) | as much as fits, at most 60% of RAM | The most RAM used for cached blocks. | Lower it to keep RAM for other programs; blocks that do not fit are read from the SSD each step. |

Out of memory in the middle of a step is handled automatically: cached blocks move out and the step
continues, and from then on more VRAM is kept free. If even that fails you get a clear error with
advice.

---

## Command line

Run `python -m airdiffusion <command> --help` for the full list. In the airdiffusion folder use
`.venv\Scripts\python` (Windows) or `.venv/bin/python` (Linux/macOS).

### Commands

| Command | What it does |
|---|---|
| `ui` | the web app (`--port 7860`, `--outputs outputs`, `--model ID`, `--no-browser`) |
| `generate MODEL -p PROMPT` | make images or edit images |
| `plan MODEL` | where each block would live on this PC and the time per step (reads file headers only) |
| `download MODEL` | download only what streaming needs (`.safetensors` weights and configs) |
| `presets` | known models, settings and licenses |
| `doctor` (or `info`) | check this PC and get advice (`--disk-test FILE` measures SSD speed) |
| `selftest` | check the engine on your GPU with tiny random models (`--device`, `--quick`) |
| `--version` | print the version |

### `generate` options

| Option | Meaning |
|---|---|
| `-p`, `--prompt` / `-n`, `--negative-prompt` | prompt / negative prompt |
| `--steps`, `--guidance`, `--true-cfg` | see [Generation settings](#generation-settings) |
| `--width`, `--height` | image size |
| `--image FILE` | an input image; repeat for several |
| `--seed N` (default 0), `--count N` (default 1) | seeds N, N+1, ... |
| `--out FILE` | output file (default `out.png`; with `--count` > 1: `out_<seed>.png`) |
| `--dtype auto\|bf16\|fp16\|fp32` | precision |
| `--device auto\|cuda\|cuda:1\|xpu\|mps\|cpu` | which device (auto: CUDA, then Intel XPU, Apple MPS, CPU) |
| `--vram-reserve`, `--ram-reserve`, `--vram-budget`, `--ram-budget` | memory options in GB |
| `--offline` | never use the network (the model must already be downloaded) |
| `--base REPO` | for a single `.safetensors` file: the diffusers repo it belongs to |
| `--component NAME`, `--file COMPONENT=PATH` | single files for other components (e.g. `--file transformer_2=low_noise.safetensors` for Wan 2.2) |
| `--pipeline-class NAME` | use another pipeline class with the same weights (e.g. an img2img variant) |
| `--gpu-generator` | draw the starting noise on the GPU (default: CPU, so seeds give the same image on every PC) |
| `--preload` | fill the VRAM/RAM caches before the first step |
| `--stats`, `--profile` | print transfer statistics / exact per-pass timings |
| `--token`, `--variant` | Hugging Face token, file variant |
| `--frames`, `--fps`, `--extra KEY=JSON` | video frames, video frame rate, any other pipeline argument |

---

## Environment variables

| Variable | Effect |
|---|---|
| `HF_HOME` | Where the Hugging Face cache (downloaded models) lives. Set it to a folder on a big drive. |
| `HF_HUB_OFFLINE=1` | Never use the network; only models already on this computer can be loaded. |
| `HF_TOKEN` | Your Hugging Face access token, as an alternative to `hf auth login` (for gated models). |
| `AIRDIFFUSION_MODELS` | Extra folders searched for models (separated by `;` on Windows, `:` elsewhere). |
| `AIRDIFFUSION_CACHE` | Where the small single-file cache is kept (default `%LOCALAPPDATA%\airdiffusion\cache` or `~/.cache/airdiffusion`). |
| `AIRDIFFUSION_DEBUG=1` | Show full error tracebacks on the command line. |
| `HTTPS_PROXY` | A proxy for downloads, if your network needs one. |

airdiffusion switches off the telemetry of the Hugging Face libraries (`HF_HUB_DISABLE_TELEMETRY`,
`DISABLE_TELEMETRY`, `DO_NOT_TRACK`) unless you set those variables yourself.

---

## The web UI server

- It listens on **127.0.0.1 only**, port 7860 (or the next free port). Other computers cannot
  connect, and you should not make it reachable from a network (no port forwarding, no tunnels).
- Every start creates a new random access token; the browser receives it from the link in the
  console. Requests without it are refused, and other websites cannot send commands to it.
- The page loads nothing from the internet.
