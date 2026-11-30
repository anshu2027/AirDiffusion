"""airdiffusion - AirLLM-style block streaming for full-precision diffusion models.

Run Qwen-Image, FLUX.1 / FLUX.2, SD3.5, Wan and other diffusers pipelines in their original
bf16 weights on GPUs with far less VRAM than the model size. Blocks are kept in VRAM when they fit,
cached in pinned RAM when that fits, and otherwise streamed from the SSD in the background while
the previous block computes.

    from airdiffusion import AirPipeline
    pipe = AirPipeline.from_pretrained("Qwen/Qwen-Image-2512")
    image = pipe("a lighthouse at dusk", num_inference_steps=50, true_cfg_scale=4.0).images[0]

Or without code: ``python -m airdiffusion ui`` (local web UI).

The torch-dependent parts are imported lazily, so the planning tools work without PyTorch.
"""

__version__ = "0.4.0"

__all__ = ["AirPipeline", "load_streamed", "StreamSettings", "StreamManager", "plan_report", "__version__"]


def __getattr__(name):
    if name == "AirPipeline":
        from .pipeline import AirPipeline

        return AirPipeline
    if name == "load_streamed":
        from .loader import load_streamed

        return load_streamed
    if name in ("StreamSettings", "StreamManager"):
        from . import streaming

        return getattr(streaming, name)
    if name == "plan_report":
        from .inspect_plan import plan_report

        return plan_report
    raise AttributeError(name)
