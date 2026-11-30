# Changes

## 0.4.0 - new web UI, public release

**Web UI**
- A redesigned, modern interface (dark and light, following your system setting): a large neutral
  image stage, a step-by-step progress bar with elapsed time and time left, image details with
  Download, Open full size, Use as reference, Reuse seed and Reuse prompt, a Recent strip with small
  previews, an Activity log, and clear error boxes with hints.
- Reference images: pick several files at once, a **+** tile to add more at any time, drag and drop
  anywhere on the page, paste from the clipboard, drag (or Shift+arrow keys) to reorder, numbers that
  show the order the model receives them in, and per-model limits (for example one image for
  Qwen-Image-Edit). Large images are scaled down in the browser; transparency and phone-photo
  rotation are kept.
- A model picker that lists the models already on this computer first, then the known models with
  their license, a link to the model page, and whether they are downloaded or gated.
- Model options: precision, base model for single files, and the memory controls (VRAM/RAM kept free,
  VRAM/RAM limits).
- Size shapes (1:1 to 16:9 and 9:16) at 1, 1.8 or 4 megapixels, rounded to what the model needs.
- A random seed every time unless you set one; a dice button picks one.
- Controls appear only when the loaded model uses them (negative prompt, guidance, true CFG,
  reference images).
- Stop now ends after the current step and skips decoding the unfinished image; finished images are
  kept. Each image appears as soon as it is saved.
- An "Outputs folder" button opens the folder with your images.
- The page remembers your prompt and settings in the browser.

**Behind it**
- Requests are validated before anything starts, with plain messages (for example "steps must be
  between 1 and 500", "Qwen-Image-Edit uses at most 1 reference image").
- Reference images are checked (size limit, real image data), rotated by their EXIF orientation, and
  limited to 10 per request.
- Out-of-memory, out-of-RAM and disk-full errors come with advice.
- Small cached previews for the Recent strip, and browser caching of output images.
- Models in the `models` folder are also found next to the `.venv` folder and in the current folder.
- `python -m airdiffusion --version`.
- Login hints use the current Hugging Face command, `hf auth login`.

**Project**
- Documentation for public use: installation guide, user guide, settings reference, models and
  licenses, disclaimer, security policy.
- The code is now released under the MIT License. Models keep their own licenses.

## 0.3.6 - image upload for Qwen-Image 2.1

- Web UI: the "Input image(s) for editing" box now appears for every loaded model that accepts input images.
  Before, it only appeared for edit-only models, so Qwen-Image 2.1 / 2.1-Turbo (generation and editing in
  one model) had no upload box.


## 0.3.5 - use models you already downloaded

- A Hub id such as `Qwen/Qwen-Image-2.1-Turbo` now uses `<airdiffusion folder>\models\Qwen-Image-2.1-Turbo`
  (or a folder of that name in `AIRDIFFUSION_MODELS`) when that folder holds the model. Before, it downloaded
  the whole model again into the Hugging Face cache on C:.


## 0.3.4 - clearer web UI status

- The web UI no longer says "connection lost" for every problem. A page left over from an earlier session
  (after run-ui.bat was restarted) now says so and points to the new link. A server-side error is shown on the
  page, with the full traceback in the console window.


## 0.3.3 - diffusers 0.43

- Fixed: with diffusers 0.43, loading a pipeline folder that leaves some components out (saved as `None`, e.g.
  a FLUX pipeline used only with precomputed prompt embeddings) failed with "expected [...] but only {...} were
  passed". Such components are now passed in as `None`, as diffusers requires. Found by the self-test on a real
  GPU.


## 0.3.2 - Windows folders, Qwen-Image 2.1 setup

- A model loaded from a Windows folder (e.g. `C:\airdiffusion\models\Qwen-Image-2.1-Turbo`) now gets its preset;
  backslash paths were not matched before, so a local folder ran with the pipeline's defaults.
- Web UI: input images with transparency keep their alpha channel for Qwen-Image 2.1 edits.
- The installer prefers Python 3.12 / 3.11 when several versions are installed, and the model extras require
  diffusers >= 0.41 and transformers >= 5.17 (the first versions that run Qwen-Image 2.1).


## 0.3.1 - Qwen-Image 2.1

- Presets for `Qwen/Qwen-Image-2.1` (40 steps, 1024x1024 by default) and `Qwen/Qwen-Image-2.1-Turbo` (8 steps).
  Both do text-to-image, and editing when you pass 1-10 images.
- Image sizes are rounded to the multiple each model needs. Qwen-Image 2.1 needs 32 (its VAE compresses
  16x), and a size like 1008 used to be refused by the pipeline. You are told when a size was rounded.
- ComfyUI's `qwen_image_2.1_turbo_bf16.safetensors` is recognised as Turbo, so it gets Turbo's 8-step
  schedule, not the base model's. ComfyUI's fused gate/up MLP weights stream in place (zero-copy).
- Checked: Qwen-Image 2.1's prefix KV cache is compatible with streaming and with in-step OOM recovery (the
  cache is overwritten, not appended). Guidance batching switches itself off when the two passes use
  different KV caches.


## 0.3.0 - single files, convert once, recovery

**Single-file checkpoints (new)**
- Full-precision single files (ComfyUI's `diffusion_models`, original BFL / Stability / Alibaba files) load
  directly: `generate qwen_image_bf16.safetensors`, `AirPipeline.from_single_file(...)`, the web UI's
  model field, and a file picker in the ComfyUI node.
- Nothing is converted or copied. diffusers' own conversion function runs on shape-only tensors,
  and every weight it produces is traced back to its bytes in the original file. Re-ordered
  pieces (e.g. FLUX's scale/shift, ~36 MB) are rearranged once into a validated cache. The cache
  is rebuilt when the file changes, and stale entries are removed.
- The model is recognised from the file (Qwen-Image family including -2512 / -Edit / -Edit-2509 / -Edit-2511, plus
  every family diffusers can read from single files). `--base` overrides it.
- The text encoder, VAE and configs come from the base repo, without downloading the base repo's copy of the
  file's weights (Qwen-Image: ~17 GB instead of ~58 GB).
- Quantized files (fp8, scaled fp8, NF4, nvfp4, GGUF) are refused, with the name of the full-precision file. So
  are pickle checkpoints, including ones renamed to `.safetensors`.
- `plan` and `download` accept single files.

**Convert once**
- fp32 (or any wider) files: each block's RAM copy is converted once, in the background, to the type the
  model runs in. This halves the RAM and the per-step copies. The result is bit-identical to converting on
  the GPU.

**Recovery instead of crashes**
- Out of VRAM in the middle of a step: cached blocks move out and the same step continues. Only if
  even fully streamed blocks cannot fit is there a clear error (smaller image / close GPU programs).
- A failed disk read is retried once from scratch. It can no longer leave a staging buffer or RAM
  copy in a broken state that would surface later.
- A new image size re-measures VRAM after its first step.
- Downloads check free disk space first and explain how to use another drive.

**Fixes**
- Spinning-disk detection ignored the vendor of virtual disks (VMs, WSL2, cloud). Those disks were
  read single-threaded even on NVMe. They are now treated as "unknown".
- Clearer Hub errors: a misspelled repo, a repo without `model_index.json` (e.g. a ComfyUI file repo), gated repos.

**Tested**
- 443 automated tests: 79 of them on the PyTorch stand-in, bit-exact. 22/22 injected bugs in the
  new code were caught.
- A 40.9 GB Qwen-Image single file with the real tensor layout was streamed end to end, with
  byte-checked placement at offsets up to 38 GiB. Scheduler soak and real-I/O stress runs were
  repeated.


## 0.2.0 - audit and low-end hardware release

**Bugs fixed (found by the new tests)**
- Race: switching a block's memory tier at runtime could free a buffer that a queued GPU copy or kernel was still reading.
- Race: after a block was promoted from RAM to VRAM, its page-locked RAM copy could be freed before the upload finished.
- Leak: staging buffers were kept forever after the last disk-streamed block left the disk tier.
- Leak: the dtype-conversion scratch buffer stayed in VRAM after `release()`.
- `plan()` showed "everything on disk" before the first run; it now shows the real plan.
- A text encoder whose token table is tied to its lm_head no longer breaks when the unused head is skipped.

**Lower minimum requirements**
- Blocks too big for the available memory are streamed in sub-modules (automatic).
- Token tables are read row by row: a prompt needs a few hundred KB instead of up to 2 GB in VRAM and RAM.
- Text encoders skip the vocabulary projection (often 1-2 GB plus a huge logits tensor) unless `generate()` runs.
- VRAM reserve and RAM reserve scale with the PC (were fixed at 3 GB and 6 GB), then get corrected from the measured activation peak after step 1.
- A RAM watchdog hands cached blocks back (they stream from disk instead) before the PC starts swapping.
- Spinning hard disks are detected (Linux) and read sequentially.

**Faster**
- Prompt and negative-prompt passes are batched into one pass when streaming: every block is read once per step instead of twice (up to ~2x on low-RAM PCs). The first batched step is verified against the normal computation.
- Raw file bytes go to the GPU, and dtype conversion happens there (no CPU conversion).
- Unbuffered disk reads (O_DIRECT / FILE_FLAG_NO_BUFFERING) go straight into page-locked memory when the model cannot stay in the file cache. Each file is verified before this mode is trusted.

**No quality compromises**
- VAE decoding is exact (one piece) by default. Tiled decoding, then CPU decoding, are used only if VRAM really runs out. Before, tiling was always on.
- dtype is chosen automatically: bf16, or fp16 on GPUs without bf16 support. `fp32` is available for exact float32 compute.

**Security**
- Only safetensors are ever loaded (`use_safetensors=True`). Downloaded configs may only name diffusers/transformers classes. Remote code is refused unless explicitly allowed.
- Safetensors headers and shard names are validated, so they cannot point outside the model folder.
- Telemetry is off. Cached models load without network access. `--offline` / `HF_HUB_OFFLINE=1` are supported.

**Easier**
- `install.bat` / `install.sh` pick and verify the right PyTorch build (NVIDIA, AMD ROCm, Intel Arc, Apple, CPU).
- A local web UI (`run-ui.bat` / `run-ui.sh`): loopback-only, with a session token and CSRF/DNS-rebinding protection.
- `doctor` checks the PC and gives concrete advice. `presets` lists known models with their recommended settings.
- Readable error messages with hints.
- Automatic device selection: CUDA > Intel XPU > Apple MPS > CPU.
