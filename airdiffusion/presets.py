"""Known models with sensible defaults (anything else in diffusers format works too).

Each preset also records the model's license and whether Hugging Face asks you to accept terms
before downloading ("gated"). The license is the model publisher's, not airdiffusion's: read it on
the model page and follow it.
"""

from __future__ import annotations

from typing import Dict, Optional

APACHE = "Apache-2.0"
QWEN_RESEARCH = "Qwen Research License (research and evaluation only)"
FLUX1_DEV = "FLUX.1 [dev] Non-Commercial License"
FLUX_NC = "FLUX Non-Commercial License"
SAI_COMMUNITY = "Stability AI Community License"

# kind:    "t2i" makes images from text (some also accept reference images), "edit" needs an input image
# images:  reference-image rules when the model takes them: min, best (recommended maximum), max
# gated:   Hugging Face asks you to accept the model's terms on its page (and log in) before downloading
PRESETS: Dict[str, dict] = {
    "Qwen/Qwen-Image-2.1": dict(
        kind="t2i", size=(1024, 1024), steps=40, call={}, negative=None,
        images=dict(min=0, best=10, max=10), license=QWEN_RESEARCH, gated=False,
        note="7B. Creates images and edits up to 10 reference images; can make transparent PNGs. "
        "About 33 GB to download. Its model card uses 2048x2048 for the best detail.",
    ),
    "Qwen/Qwen-Image-2.1-Turbo": dict(
        kind="t2i", size=(1024, 1024), steps=8, call={}, negative=None,
        images=dict(min=0, best=10, max=10), license=QWEN_RESEARCH, gated=False,
        note="7B, 8 steps (fast, uses its own schedule). Creates and edits like Qwen-Image 2.1. About 33 GB to download.",
    ),
    "Qwen/Qwen-Image-2512": dict(
        kind="t2i", size=(1328, 1328), steps=50, call=dict(true_cfg_scale=4.0), negative=" ",
        license=APACHE, gated=False,
        note="20B. Excellent text rendering. About 58 GB to download.",
    ),
    "Qwen/Qwen-Image": dict(
        kind="t2i", size=(1328, 1328), steps=50, call=dict(true_cfg_scale=4.0), negative=" ",
        license=APACHE, gated=False,
        note="20B, the original August 2025 release. About 58 GB to download.",
    ),
    "Qwen/Qwen-Image-Edit-2511": dict(
        kind="edit", size=None, steps=40, call=dict(true_cfg_scale=4.0, guidance_scale=1.0), negative=" ",
        images=dict(min=1, best=3, max=10), license=APACHE, gated=False,
        note="20B image editor. Works best with 1-3 reference images.",
    ),
    "Qwen/Qwen-Image-Edit-2509": dict(
        kind="edit", size=None, steps=40, call=dict(true_cfg_scale=4.0, guidance_scale=1.0), negative=" ",
        images=dict(min=1, best=3, max=10), license=APACHE, gated=False,
        note="20B image editor. Works best with 1-3 reference images.",
    ),
    "Qwen/Qwen-Image-Edit": dict(
        kind="edit", size=None, steps=50, call=dict(true_cfg_scale=4.0), negative=" ",
        images=dict(min=1, best=1, max=1), license=APACHE, gated=False,
        note="20B image editor (first release). Uses exactly one reference image.",
    ),
    "black-forest-labs/FLUX.1-dev": dict(
        kind="t2i", size=(1024, 1024), steps=50, call=dict(guidance_scale=3.5), negative=None,
        license=FLUX1_DEV, gated=True,
        note="12B. Gated: accept the license on its model page and log in before the first download.",
    ),
    "black-forest-labs/FLUX.1-Krea-dev": dict(
        kind="t2i", size=(1024, 1024), steps=28, call=dict(guidance_scale=4.5), negative=None,
        license=FLUX1_DEV, gated=True,
        note="12B with a photographic look. Gated: accept the license on its model page and log in first.",
    ),
    "black-forest-labs/FLUX.1-schnell": dict(
        kind="t2i", size=(1024, 1024), steps=4, call=dict(guidance_scale=0.0, max_sequence_length=256), negative=None,
        license=APACHE, gated=True,
        note="12B, 4 steps. Gated: accept the terms on its model page and log in first.",
    ),
    "black-forest-labs/FLUX.2-dev": dict(
        kind="t2i", size=(1024, 1024), steps=50, call=dict(guidance_scale=4.0), negative=None,
        license=FLUX_NC, gated=True,
        note="32B plus a 24B text encoder (about 110 GB). Gated. Needs a lot of disk space.",
    ),
    "Tongyi-MAI/Z-Image-Turbo": dict(
        kind="t2i", size=(1024, 1024), steps=9, call=dict(guidance_scale=0.0), negative=None,
        license=APACHE, gated=False,
        note="6B, very fast (8 model evaluations).",
    ),
    "stabilityai/stable-diffusion-3.5-large": dict(
        kind="t2i", size=(1024, 1024), steps=28, call=dict(guidance_scale=3.5), negative="",
        license=SAI_COMMUNITY, gated=True,
        note="8B. Gated: accept the license on its model page and log in first.",
    ),
}


def model_page(repo: str) -> str:
    return f"https://huggingface.co/{repo}"


def preset_name(model: str) -> Optional[str]:
    """The preset key for a Hub id or a local folder/file named after one (else None)."""
    if not isinstance(model, str) or not model:
        return None
    if model in PRESETS:
        return model
    low = model.replace("\\", "/").lower().rstrip("/")  # also Windows paths (D:\\models\\Qwen-Image-2.1)
    for k in PRESETS:  # also match a local folder named after the repo
        short = k.split("/")[-1].lower()
        if low.endswith("/" + short) or low == short:
            return k
    return None


def preset_for(model: str) -> Optional[dict]:
    name = preset_name(model)
    return PRESETS[name] if name else None


def describe() -> str:
    lines = []
    for k, v in PRESETS.items():
        size = "input size" if v["size"] is None else f"{v['size'][0]}x{v['size'][1]}"
        lines.append(f"  {k:42s} {v['kind']:4s} {v['steps']:>3d} steps  {size:10s} {v['note']}")
        lines.append(f"  {'':42s} license: {v['license']}{' (gated)' if v.get('gated') else ''}  {model_page(k)}")
    return "\n".join(lines)
