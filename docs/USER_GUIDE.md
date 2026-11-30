# User guide

- [Starting and stopping](#starting-and-stopping)
- [Getting models](#getting-models)
- [Your first image](#your-first-image)
- [The web UI, part by part](#the-web-ui-part-by-part)
- [Editing and combining images](#editing-and-combining-images)
- [Outputs](#outputs)
- [Getting good speed](#getting-good-speed)
- [Command line](#command-line)
- [Python](#python)
- [ComfyUI](#comfyui)
- [How airdiffusion works](#how-airdiffusion-works)
- [Troubleshooting](#troubleshooting)

Commands below are written for Windows and run in a terminal opened in the airdiffusion folder
(in Explorer: click the address bar, type `cmd`, press Enter). On Linux and macOS, use
`.venv/bin/python` and `.venv/bin/hf` instead of `.venv\Scripts\python` and `.venv\Scripts\hf`.

> Before you use a model, read its license and usage terms on its model page and follow them.
> See [Models and licenses](MODELS.md) and the [disclaimer](../DISCLAIMER.md).

---

## Starting and stopping

- **Start:** double-click `run-ui.bat` (Linux/macOS: `./run-ui.sh`). A console window opens and your
  browser shows the app. The link contains a random access token that changes every time you start.
- **Keep the console window open.** It shows download progress and detailed errors.
- **Stop:** close the console window or press **Ctrl+C** in it. Loaded models are released.
- **The page says it belongs to an earlier session:** you restarted airdiffusion. Use the new link
  printed in the console window.

Options for `run-ui.bat` (run it from a terminal; they are passed on to `python -m airdiffusion ui`):

| Command | What it does |
|---|---|
| `run-ui.bat --port 7861` | use another port (the default is 7860; the next free one is used if it is busy) |
| `run-ui.bat --outputs D:\my-images` | save images in another folder |
| `run-ui.bat --model Qwen/Qwen-Image-2.1-Turbo` | load a model right away |
| `run-ui.bat --no-browser` | do not open the browser (copy the link from the console) |

---

## Getting models

airdiffusion runs models in the **diffusers format** (a folder with `model_index.json` and
sub-folders such as `transformer`, `text_encoder`, `vae`), and full-precision **single
`.safetensors` files** such as the ones ComfyUI uses. It does not run GGUF, fp8 or other quantized
files. See [MODELS.md](MODELS.md) for the list of known models, their sizes and licenses.

### Option A: let airdiffusion download it

Pick a model from the list in the app (or type its Hugging Face id, like `Qwen/Qwen-Image-2.1-Turbo`)
and press **Load model**. The first time, the weights download into the Hugging Face cache
(`C:\Users\<you>\.cache\huggingface\hub`). Progress is shown in the console window. Only the files
streaming needs are downloaded (`.safetensors` weights and configs).

To keep the cache on another drive, set the environment variable `HF_HOME` (for example
`D:\hf-cache`) before starting airdiffusion.

### Option B: download it yourself into the `models` folder (recommended for big models)

This keeps everything in one place and lets you resume large downloads:

```bat
.venv\Scripts\hf download Qwen/Qwen-Image-2.1-Turbo --local-dir models\Qwen-Image-2.1-Turbo
```

- Name the folder exactly like the part of the id after the `/` (`Qwen-Image-2.1-Turbo`).
- The model then appears under **On this computer** in the model list. Typing the Hugging Face id
  (`Qwen/Qwen-Image-2.1-Turbo`) also uses this folder: nothing is downloaded again.
- If the download stops, run the same command again: it continues.
- More folders can be searched: set `AIRDIFFUSION_MODELS` to one or more folders (separated by `;`
  on Windows, `:` elsewhere).

### Option C: a single `.safetensors` file (for example from ComfyUI)

Put the file in `models` (or `models\diffusion_models`, `models\checkpoints`, `models\unet`), or
paste its full path into the model field. airdiffusion recognises which model it is and loads the
matching text encoder and VAE from that model's diffusers repo (downloaded once if needed; the
repo's own copy of the big weights is skipped). If it cannot tell, set **Model options → Base
model**, for example `Qwen/Qwen-Image`.

### Gated models

Some publishers (for example of FLUX and Stable Diffusion 3.5) require you to accept their terms before downloading:

1. Create a free account on [huggingface.co](https://huggingface.co) and open the model page.
2. Read the license and accept it on the page.
3. Create an access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
   (type "Read").
4. Log in once from the airdiffusion folder, and paste the token when asked:

   ```bat
   .venv\Scripts\hf auth login
   ```

   (Alternatively, set the environment variable `HF_TOKEN` to the token.)

### Working offline

Once your models are downloaded, set `HF_HUB_OFFLINE=1` before starting airdiffusion. Nothing is
then downloaded or checked online; the top bar of the app shows **Offline mode**. The command line
has `--offline` for the same purpose.

---

## Your first image

1. Start the app (`run-ui.bat`).
2. Click the **Model** field and pick `Qwen/Qwen-Image-2.1-Turbo` (fast, 8 steps) or another model.
   The note under the field shows its size and license. Read the license on the **Model page** link.
3. Press **Load model**. The first time this downloads the model (about 33 GB for this one) and
   plans where each block goes. The dot next to *Model* turns green and says **Ready**.
4. Write a prompt, for example *"a lighthouse on a cliff at dusk, warm light in the windows, film photo"*.
5. Press **Generate** (or **Ctrl+Enter**). The bar under the picture shows each denoising step, the
   elapsed time and an estimate of the time left. The first image after loading is slower, because
   the model's blocks are being placed in VRAM and RAM.
6. The image appears in the large view and in **Recent**, and is saved in the `outputs` folder.

---

## The web UI, part by part

![The web UI in light mode](images/ui-light.png)

<sub>The pictures in the screenshots are placeholder illustrations, not model output.</sub>

### Top bar

Your GPU and its memory, free RAM, **Offline mode** when downloads are switched off, and
**Outputs folder**, which opens the folder with your images.

### Model

- **The model field** lists models found on this computer first, then the known models (downloaded
  on first use, labelled *Downloaded* or *On this computer* when they already are, and *Gated* when
  you must accept terms first). You can also type any Hugging Face id, a folder or a file path.
- **Load model** loads it (and replaces the model that was loaded). **Unload** frees the memory.
- **Model options** (applied the next time you load a model):
  - *Precision*: Automatic is right for almost everyone. See [SETTINGS.md](SETTINGS.md#precision).
  - *Base model*: only for single `.safetensors` files that are not recognised automatically.
  - *VRAM kept free / RAM kept free / VRAM limit / RAM limit*: memory controls, see
    [SETTINGS.md](SETTINGS.md#memory-options). Leave them on Auto unless you have a problem.

### Prompt

Describe the image you want, or, with reference images, what to change. The **negative prompt**
(click to open it) lists what to avoid; it appears only for models that use one. Leave it empty to
use the model's default.

### Reference images

Reference images are used by models that edit or combine images (Qwen-Image-Edit, Qwen-Image 2.1,
FLUX.2 and others). For models that only make images from text, this section says *Not used by this
model*.

- **Add images** opens a file picker. **Select several files at once** (hold Ctrl or Shift while
  clicking).
- The **+ Add** tile stays after the images, so you can add more at any time.
- You can also **drag files** from Explorer anywhere onto the page, or **paste** an image (Ctrl+V),
  for example a screenshot.
- **Use as reference** under a result adds that result.
- The **numbers** on the tiles are the order the model receives the images in. **Drag a tile** to
  reorder, or focus it and press **Shift+←/→**. Remove one with its **×** button or the Delete key.
- Limits: up to 10 images. Each model has its own rules (for example Qwen-Image-Edit uses exactly one
  image, Qwen-Image-Edit-2509/2511 works best with 1 to 3). The app tells you when you go over.
- Very large images (longer side over 2048 pixels) are scaled down in the browser before sending;
  editing models work at about 1 megapixel anyway. Transparency is kept. Phone photos are rotated
  the way they are shown.

### Size

- **Auto** uses the model's default size, or, for editing models, the shape of your reference image.
- The **shape buttons** (1:1, 4:3, 16:9, ...) fill in a width and height for the chosen
  **Resolution** (1, 1.8 or 4 megapixels).
- You can type any **Width** and **Height**. They are rounded to the multiple the model needs (16 for
  most models, 32 for Qwen-Image 2.1); the app tells you when it rounds.
- Bigger images take longer and need more VRAM.

### Settings

- **Steps**: how many denoising steps. Empty means the model's recommended number (shown in grey).
  Turbo and schnell models are made for their few steps.
- **Images**: how many images to make in a row (1 to 16). They use seeds *seed, seed+1, ...*
- **Seed**: empty means a new random seed every time. The dice picks a random number; a fixed
  seed with the same settings gives the same image again.
- **Advanced → Guidance / True CFG scale**: how closely to follow the prompt. Empty means the model's
  default. Only the ones the loaded model uses are shown. See [SETTINGS.md](SETTINGS.md).

### Generate, Stop and progress

![Progress while generating: one segment per denoising step](images/ui-progress-dark.png)

- **Generate** (Ctrl+Enter) starts. With *Images* above 1 the button says how many.
- The progress bar has one segment per denoising step and shows *step / steps*, *image k of n*, the
  elapsed time and the estimated time left. The browser tab title shows the step too.
- **Stop** ends after the current step. Finished images are kept; the unfinished one is dropped.

### Results

- The large view shows the newest image. Transparent areas show a checkerboard.
- Under it: the seed, size and time, and **Download**, **Open full size**, **Use as reference**,
  **Reuse seed** and **Reuse prompt**.
- **Recent** shows the last images; click one to view it.
- **Activity** shows what airdiffusion is doing (loading plan, notes, errors). Error messages also
  appear in a red box above the picture, often with a hint.

The page remembers your prompt and settings in the browser (not your reference images).

---

## Editing and combining images

1. Load a model that takes images: `Qwen/Qwen-Image-Edit-2511`, `Qwen/Qwen-Image-Edit-2509`,
   `Qwen/Qwen-Image-Edit`, `Qwen/Qwen-Image-2.1` or `-Turbo`.
2. Add one or more reference images.
3. Describe the change: *"replace the sky with a starry night"*, *"turn this photo into a
   watercolor painting"*, *"put the cat from the first image on the sofa from the second image"*.
4. Leave **Size** on **Auto** to keep the shape of the input.

Tips: be specific about what should stay the same; refer to several images by their order; check the
model card for the phrasing the model was trained with. Only edit images you have the right to use,
and respect other people's privacy and likeness.

---

## Outputs

- Images are saved as PNG in the `outputs` folder (or the folder you chose with `--outputs`).
- File names look like `20260130-142501_a-lighthouse-on-a-cliff_123456.png`: date, time, the
  beginning of the prompt, and the seed.
- The prompt, seed, steps, size, guidance, model and time are stored **inside each PNG** (a text
  field called `parameters`, in JSON). The app reads it back for **Recent**, and you can read it
  with any PNG metadata viewer, or in Python:
  `json.loads(PIL.Image.open(path).info["parameters"])`.
  Remove metadata before sharing an image if you do not want to share the prompt.

---

## Getting good speed

- **Keep the model loaded** between images. The first image after loading is the slowest.
- **More RAM helps most.** Blocks that fit in RAM are not read from the disk again. Close browsers
  with many tabs and other big programs while generating.
- **Use an NVMe SSD** for the models. A hard disk is very slow for streaming.
- **Turbo models** (Qwen-Image-2.1-Turbo, Z-Image-Turbo, FLUX.1-schnell) need far fewer steps.
- **Smaller sizes** are faster; try ideas at 1 megapixel and go bigger for the final image.
- Check the plan: `.venv\Scripts\python -m airdiffusion plan Qwen/Qwen-Image-2512` shows what goes to
  VRAM, RAM and disk on your PC and estimates the time per step.

---

## Command line

Run these from a terminal in the airdiffusion folder (`.venv\Scripts\python -m airdiffusion ...`):

| Command | What it does |
|---|---|
| `python -m airdiffusion --help` | all commands; `<command> --help` lists its options |
| `python -m airdiffusion presets` | known models with their settings and licenses |
| `python -m airdiffusion doctor` | checks this PC and gives advice |
| `python -m airdiffusion plan Qwen/Qwen-Image-2512` | where each block would live on this PC, with a time estimate (reads file headers only) |
| `python -m airdiffusion download Qwen/Qwen-Image-2512` | downloads only what streaming needs, into the Hugging Face cache |
| `python -m airdiffusion generate Qwen/Qwen-Image-2.1-Turbo -p "a red fox in snow" --seed 1` | makes one image (saved as `out.png`) |
| `python -m airdiffusion generate Qwen/Qwen-Image-Edit-2511 -p "make it night" --image in.png --out night.png` | edits an image |
| `python -m airdiffusion generate black-forest-labs/FLUX.1-dev -p "a cat" --width 1024 --height 768 --count 4` | four images with seeds 0 to 3 |
| `python -m airdiffusion generate models\qwen_image_bf16.safetensors -p "a cat"` | a single-file checkpoint |
| `python -m airdiffusion selftest` | checks the engine on your GPU (a few minutes, no download) |
| `python -m airdiffusion ui` | the web app (what `run-ui.bat` starts) |

All options are listed in [SETTINGS.md](SETTINGS.md#command-line).

---

## Python

```python
from airdiffusion import AirPipeline

pipe = AirPipeline.from_pretrained("Qwen/Qwen-Image-2512")   # precision, device and memory: automatic
image = pipe("a lighthouse at dusk", num_inference_steps=50, true_cfg_scale=4.0).images[0]
image.save("lighthouse.png")
pipe.print_stats()      # where blocks live, bytes moved, step times
pipe.release()          # give VRAM / RAM back without unloading
```

`pipe` behaves like the normal diffusers pipeline; every pipeline argument works. Other entry points:
`AirPipeline.from_single_file(path, base="Qwen/Qwen-Image")` for single files, and
`airdiffusion.load_streamed(repo, "transformer")` to stream one model into a pipeline you build
yourself.

---

## ComfyUI

1. Copy the `comfyui_airdiffusion` folder into `ComfyUI/custom_nodes/`.
2. Install airdiffusion into **ComfyUI's** Python environment, for example:
   `"<ComfyUI python>" -m pip install -e "<path to airdiffusion>[models]"`
   (ComfyUI already has PyTorch; this adds airdiffusion, diffusers and transformers.)
3. Restart ComfyUI. Three nodes appear: **AirDiffusion Load** (a diffusers model, or a full-precision
   file from `models/diffusion_models`), **AirDiffusion Generate** (text-to-image, or editing when
   images are connected) and **AirDiffusion Release** (frees VRAM/RAM).

The nodes run the whole diffusers pipeline and return a normal ComfyUI IMAGE, so they combine with
other nodes (save, upscale, ...). They do not replace ComfyUI's MODEL/KSampler path.

---

## How airdiffusion works

- **Meta-device model and hooks.** The real diffusers/transformers model class is built without
  memory. Hooks bind a block's weights just before the block runs and release them right after.
- **Three tiers.** Blocks go to VRAM first, then page-locked RAM, then the SSD. Disk-resident blocks
  are spread out so their reads hide behind computation.
- **Background pipeline.** Disk reads run on worker threads; copies to the GPU run on a separate CUDA
  stream. The block order is learned from the first pass.
- **Zero-copy disk path.** When a model cannot stay in the OS file cache, blocks are read unbuffered
  (O_DIRECT / FILE_FLAG_NO_BUFFERING) straight into page-locked memory, and converted on the GPU.
- **Convert once.** Files stored in a wider type than the model runs in (fp32 file, bf16 compute) are
  converted once per block into RAM, which halves RAM use and copy volume, with identical results.
- **Single files without conversion.** diffusers' own conversion code runs on shape-only tensors and
  every converted weight is traced back to its bytes in the original file. Only pieces stored in a
  different order are rearranged once into a small validated cache.
- **Measured memory.** After the first step the real activation peak is known; spare VRAM is filled
  with more blocks, or blocks move out if VRAM was tight. A watchdog gives RAM back to other programs.
- **Guidance batching.** The prompt and negative-prompt passes are run as one batched pass, so each
  block is read once per step. The first fused step is checked against the normal computation; any
  difference switches batching off for good.
- **Exact decoding first.** The VAE decodes in one piece; only if VRAM runs out does it free cached
  blocks, then decode in tiles, then on the CPU.
- **Recovery.** Running out of VRAM mid-step moves cached blocks to RAM and continues the same step.
  A failed disk read is retried once.

---

## Troubleshooting

Start with `.venv\Scripts\python -m airdiffusion doctor`: it checks the GPU, driver, memory and disk
and gives specific advice.

| Problem | What to do |
|---|---|
| The page says *airdiffusion can't be reached* | The console window was closed or crashed. Start `run-ui.bat` again and use the new link. |
| The page says it *belongs to an earlier session* | Use the new link printed in the console window (it ends with `?token=...`). |
| A model downloads again although you already have it | Put it in `models\<name after the slash>` (see [Getting models](#getting-models)), or pick it under *On this computer*. |
| *Gated* / 401 / 403 errors | Accept the license on the model page and log in with `.venv\Scripts\hf auth login`. |
| *The GPU ran out of memory* | Use a smaller size or fewer reference images; close other programs that use the GPU; raise *VRAM kept free* in Model options and load the model again. |
| *The computer ran out of RAM* or everything becomes slow | Close other programs; set *RAM kept free* higher (or a *RAM limit*) and load the model again. |
| Black or noisy images on GTX 10xx / 16xx or RTX 20xx cards | These GPUs have no bfloat16. Set *Precision* to **fp32** and load the model again. |
| Very slow steps | See [Getting good speed](#getting-good-speed). Check `plan`: how many GB are read from disk per step? |
| *quantized checkpoint* / *GGUF* refused | airdiffusion only runs full-precision weights. Use the bf16/fp16/fp32 file of the model. |
| *could not tell which model* | Set **Model options → Base model** (command line: `--base`), for example `Qwen/Qwen-Image-Edit-2509`. |
| The disk is full | Free space, or move the Hugging Face cache with `HF_HOME`. |
| Something else | Run `selftest`, then report the problem with the outputs of `doctor` and `selftest` and the error from the console window (remove anything private). |
