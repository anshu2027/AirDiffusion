# Models and licenses

airdiffusion does **not** include or distribute any model. You download models from their
publishers (usually through Hugging Face), and each one comes with **its own license and usage
terms**. Those terms are set by the publisher, not by airdiffusion, and they apply to you when you
download and use the model.

**Before you use a model:**

1. Open its model page (links below) and read the license and the model card.
2. Check what you may do with it: some licenses allow research and evaluation only, some forbid
   commercial use, some require you to accept terms or attribute the model, and most have rules
   about prohibited uses.
3. Follow the publisher's usage guidance and acceptable-use rules, and the laws that apply to you.

License names below are as listed on each model page when this guide was written. Licenses can
change, and the model page is always what counts. This is not legal advice.

---

## Known models

These have tested default settings (see [SETTINGS.md](SETTINGS.md#recommended-settings-per-model)).

| Model | What it does | Download size (about) | License (as listed on the model page) | Accept terms first? |
|---|---|---|---|---|
| [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | 7B; makes images and edits up to 10 reference images; transparent PNGs | 33 GB | Qwen Research License (research and evaluation; commercial use needs a separate license from the publisher) | no |
| [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | the same, in 8 steps | 33 GB | Qwen Research License | no |
| [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) | 20B; images, excellent text rendering | 58 GB | Apache-2.0 | no |
| [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) | 20B; the original release | 58 GB | Apache-2.0 | no |
| [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | 20B image editor, 1 to 3 images | 58 GB | Apache-2.0 | no |
| [Qwen/Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) | 20B image editor, 1 to 3 images | 58 GB | Apache-2.0 | no |
| [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) | 20B image editor, one image | 58 GB | Apache-2.0 | no |
| [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | 12B; images | 34 GB | FLUX.1 [dev] Non-Commercial License | yes |
| [black-forest-labs/FLUX.1-Krea-dev](https://huggingface.co/black-forest-labs/FLUX.1-Krea-dev) | 12B; photographic look | 34 GB | FLUX.1 [dev] Non-Commercial License | yes |
| [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | 12B; images in 4 steps | 34 GB | Apache-2.0 | yes |
| [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) | 32B + 24B text encoder; images and multi-reference editing | 110 GB | FLUX Non-Commercial License | yes |
| [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | 6B; very fast | 20 GB | Apache-2.0 | no |
| [stabilityai/stable-diffusion-3.5-large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) | 8B; images | 27 GB | Stability AI Community License | yes |

The web UI shows the license of the selected model with a link to its page, and
`python -m airdiffusion presets` prints the same table.

**"Accept terms first"** (gated) models: create a Hugging Face account, accept the terms on the model
page, then log in once with `.venv\Scripts\hf auth login` (see the
[user guide](USER_GUIDE.md#gated-models)).

---

## Other models

Any model in the **diffusers format** works too: a Hugging Face repo id or a local folder that
contains `model_index.json`. That includes video models such as Wan 2.x (use the command line
`generate` with `--frames`; videos are saved as MP4 and shown in the web UI). Read each model's
license the same way.

Not supported, by design:

- **Quantized files** (GGUF, fp8, scaled fp8, NF4, nvfp4): they lower quality, and airdiffusion's
  point is running the original weights. You get a clear message naming the full-precision file to
  use instead.
- **Pickle checkpoints** (`.ckpt`, `.pt`, `.bin`): they can run code when opened. Only `.safetensors`
  is loaded. A pickle or GGUF file renamed to `.safetensors` is recognised and refused.
- Repositories that need custom code (`trust_remote_code`).

---

## Single-file checkpoints

A full-precision `.safetensors` file (for example from `ComfyUI/models/diffusion_models`) can be used
directly. Pick it in the web UI under *On this computer* (if it is in the `models` folder), paste its
path into the model field, or pass the path on the command line.

- **Recognised automatically:** the Qwen-Image family (Qwen-Image, -2512, -Edit, -Edit-2509,
  -Edit-2511, 2.1, 2.1-Turbo), FLUX.1 (dev, Krea, schnell, fill, depth), FLUX.2, SD3/3.5, Z-Image, Wan,
  LTX, HiDream and the other families diffusers can read from single files. Otherwise set the base
  model (web UI: Model options; command line: `--base`).
- **Nothing is converted or copied.** Weights are read in place from the file. Only pieces stored
  in a different order (for example FLUX's final scale/shift, about 36 MB) are rearranged once into
  a small cache, which is rebuilt automatically if the file changes.
- **The rest of the model** (text encoder, VAE, tokenizer, scheduler settings) comes from the base
  model's diffusers repo and is downloaded once if needed, without the repo's own copy of the big
  weights (for Qwen-Image about 17 GB instead of 58 GB).
- The license of the base model applies to the single file as well.

---

## Disk space planning

- Model sizes are listed above; the Hugging Face cache needs that much free space per model.
- airdiffusion checks the free space before a download starts.
- Models are read from disk while you generate, so keep them on an **SSD** (NVMe if you can).
- Move the cache with the `HF_HOME` environment variable, or keep models in the `models` folder (see
  the [user guide](USER_GUIDE.md#getting-models)).
