"""ComfyUI nodes for airdiffusion (optional).

Install: copy this folder into ComfyUI/custom_nodes/ and install the library into ComfyUI's Python:
    <ComfyUI python> -m pip install -e <path to airdiffusion>      (needs diffusers + transformers)

Nodes
  * AirDiffusion Load      - load any diffusers pipeline repo/folder with streamed weights, or a
                             full-precision file from ComfyUI's models/diffusion_models folder
                             (e.g. qwen_image_bf16.safetensors) - streamed straight from that file
  * AirDiffusion Generate  - text-to-image, or edit/img2img when images are connected
  * AirDiffusion Release   - give all VRAM / pinned RAM back (e.g. before running other models)

These nodes run the diffusers pipeline end to end and output a normal ComfyUI IMAGE, so they can
be combined with any ComfyUI nodes (save, upscale, face detailer ...). They do not replace
ComfyUI's own MODEL/KSampler path.
"""

from __future__ import annotations

_PIPES = {}


def _to_pil(images):
    import numpy as np
    from PIL import Image

    out = []
    for img in images:  # ComfyUI IMAGE: [B, H, W, C] float 0..1
        arr = (img.clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        out.append(Image.fromarray(arr))
    return out


def _to_tensor(pils):
    import numpy as np
    import torch

    arrs = [np.asarray(p.convert("RGB"), dtype=np.float32) / 255.0 for p in pils]
    return torch.from_numpy(np.stack(arrs, 0))


def _diffusion_model_files():
    try:
        import folder_paths  # ComfyUI

        names = [n for n in folder_paths.get_filename_list("diffusion_models") if n.lower().endswith((".safetensors", ".sft"))]
    except Exception:  # noqa: BLE001 - not running inside ComfyUI
        names = []
    return ["(use the model field)"] + sorted(names)


def _diffusion_model_path(name):
    import folder_paths  # ComfyUI

    path = folder_paths.get_full_path("diffusion_models", name)
    if not path:
        raise FileNotFoundError(f"{name} is not in ComfyUI's diffusion_models folder")
    return path


class AirDiffusionLoad:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("STRING", {"default": "Qwen/Qwen-Image-2512", "multiline": False}),
                "dtype": (["auto", "bf16", "fp16", "fp32"], {"default": "auto"}),
                "vram_reserve_gb": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 64.0, "step": 0.25, "tooltip": "0 = automatic (measured on the first step)"}),
                "ram_budget_gb": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1024.0, "step": 0.5, "tooltip": "0 = automatic"}),
                "vram_budget_gb": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1024.0, "step": 0.5, "tooltip": "0 = automatic"}),
            },
            "optional": {
                "diffusion_model": (_diffusion_model_files(), {"tooltip": "a full-precision single file from models/diffusion_models (streamed from that file; the text encoder and VAE come from the base model)"}),
                "base_model": ("STRING", {"default": "", "tooltip": "diffusers repo the single file belongs to (empty = recognised from the file)"}),
                "pipeline_class": ("STRING", {"default": "", "tooltip": "e.g. QwenImageImg2ImgPipeline (empty = from model_index.json)"}),
                "hf_token": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("AIRPIPE",)
    FUNCTION = "load"
    CATEGORY = "airdiffusion"

    def load(self, model, dtype, vram_reserve_gb, ram_budget_gb, vram_budget_gb, diffusion_model="", base_model="", pipeline_class="", hf_token=""):
        from airdiffusion import AirPipeline

        base = (base_model or "").strip() or None
        if diffusion_model and not str(diffusion_model).startswith("("):
            model = _diffusion_model_path(diffusion_model)
        elif base is not None and not model.lower().endswith((".safetensors", ".sft")):
            base = None  # a base only matters for single files
        key = (model, base, dtype, vram_reserve_gb, ram_budget_gb, vram_budget_gb, pipeline_class)
        if key in _PIPES:
            return (_PIPES[key],)
        for k, p in list(_PIPES.items()):  # one streamed pipeline at a time
            p.close()
            del _PIPES[k]
        pipe = AirPipeline.from_pretrained(
            model,
            base=base,
            dtype=dtype,
            pipeline_class=pipeline_class or None,
            vram_reserve_gb=vram_reserve_gb or None,
            ram_budget_gb=ram_budget_gb or None,
            vram_budget_gb=vram_budget_gb or None,
            token=hf_token or None,
        )
        _PIPES[key] = pipe
        return (pipe,)


class AirDiffusionGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipe": ("AIRPIPE",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": " ", "multiline": True}),
                "steps": ("INT", {"default": 30, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "true_cfg_scale for Qwen-Image, guidance_scale for Flux/others"}),
                "width": ("INT", {"default": 1328, "min": 256, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 1328, "min": 256, "max": 4096, "step": 16}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "image": ("IMAGE",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "only used by img2img pipelines"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "airdiffusion"

    def generate(self, pipe, prompt, negative_prompt, steps, cfg, width, height, seed, image=None, image_2=None, image_3=None, strength=0.8):
        import torch

        accepted = set(pipe.call_signature())
        kw = {"prompt": prompt, "num_inference_steps": steps, "width": width, "height": height}
        if "true_cfg_scale" in accepted:
            kw["true_cfg_scale"] = cfg
        elif "guidance_scale" in accepted:
            kw["guidance_scale"] = cfg
        if "negative_prompt" in accepted and negative_prompt is not None:
            kw["negative_prompt"] = negative_prompt
        imgs = []
        for im in (image, image_2, image_3):
            if im is not None:
                imgs.extend(_to_pil(im))
        if imgs:
            if "image" not in accepted:
                raise ValueError(f"{type(pipe.pipe).__name__} does not take input images; load an edit/img2img pipeline")
            kw["image"] = imgs[0] if len(imgs) == 1 else imgs
            if "strength" in accepted:
                kw["strength"] = strength
        kw = {k: v for k, v in kw.items() if k in accepted}
        kw["generator"] = torch.Generator(device="cpu").manual_seed(int(seed) % (2 ** 63))
        out = pipe(**kw)
        return (_to_tensor(out.images),)


class AirDiffusionRelease:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "release"
    CATEGORY = "airdiffusion"

    def release(self, image):
        for p in _PIPES.values():
            p.release()
        return (image,)


NODE_CLASS_MAPPINGS = {
    "AirDiffusionLoad": AirDiffusionLoad,
    "AirDiffusionGenerate": AirDiffusionGenerate,
    "AirDiffusionRelease": AirDiffusionRelease,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AirDiffusionLoad": "AirDiffusion Load (streamed, full precision)",
    "AirDiffusionGenerate": "AirDiffusion Generate",
    "AirDiffusionRelease": "AirDiffusion Release VRAM/RAM",
}
