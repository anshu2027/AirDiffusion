# models

Put models you download yourself here. airdiffusion looks in this folder first, so a model that is
here is never downloaded again.

- **A diffusers model**: one folder per model, named like the part of its Hugging Face id after the
  `/`. For example, `Qwen/Qwen-Image-2.1-Turbo` goes in `models/Qwen-Image-2.1-Turbo`:

  ```
  .venv\Scripts\hf download Qwen/Qwen-Image-2.1-Turbo --local-dir models\Qwen-Image-2.1-Turbo
  ```

- **A single full-precision `.safetensors` file** (for example from ComfyUI): put it directly in this
  folder, or in `models/diffusion_models`, `models/checkpoints` or `models/unet`.

Models found here are listed under **On this computer** in the web UI. Read and follow each model's
license (see docs/MODELS.md). Model files are never part of the airdiffusion repository.
