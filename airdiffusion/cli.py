"""Command line interface.

    airdiffusion plan Qwen/Qwen-Image                      # where would each block live? (no download)
    airdiffusion generate Qwen/Qwen-Image -p "a cat" --steps 30 --true-cfg 4
    airdiffusion generate black-forest-labs/FLUX.1-dev -p "a cat" --guidance 3.5
    airdiffusion generate Qwen/Qwen-Image-Edit-2509 -p "make it night" --image in.png
    airdiffusion generate qwen_image_bf16.safetensors -p "a cat"   # a ComfyUI / single-file checkpoint
    airdiffusion download Qwen/Qwen-Image                  # fetch only what streaming needs
    airdiffusion ui                                        # local web UI in your browser
    airdiffusion doctor                                    # check this PC and get advice
    airdiffusion presets                                   # known models + recommended settings
    airdiffusion selftest                                  # verify the engine on your GPU (1-2 min)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time


def _add_memory_args(p):
    g = p.add_argument_group("memory")
    g.add_argument("--vram-budget", type=float, default=None, help="GB of VRAM for cached blocks (default: auto)")
    g.add_argument("--vram-reserve", type=float, default=None, help="GB of VRAM kept free for activations (default: auto, then measured)")
    g.add_argument("--ram-budget", type=float, default=None, help="GB of pinned RAM for cached blocks (default: auto)")
    g.add_argument("--ram-reserve", type=float, default=None, help="GB of RAM left to the OS and other apps (default: auto)")


def _add_single_file_args(p):
    g = p.add_argument_group("single-file checkpoints (ComfyUI / original .safetensors files)")
    g.add_argument("--base", default=None, help="diffusers repo the file belongs to (default: recognised from the file)")
    g.add_argument("--component", default=None, help="which pipeline component the file is (default: the denoiser)")
    g.add_argument("--file", action="append", default=None, metavar="COMPONENT=PATH",
                   help="another single file for a component, e.g. --file transformer_2=low_noise.safetensors")


def _files(items):
    out = {}
    for item in items or []:
        k, sep, v = item.partition("=")
        if not sep or not k or not v:
            raise ValueError(f"--file expects COMPONENT=PATH, got {item!r}")
        out[k.strip()] = v.strip()
    return out


def _single_file_target(a):
    """(repo, single file or None, files, component) for the model argument of a command."""
    from .singlefile import check_single_file, infer_base, looks_like_single_file

    files = _files(getattr(a, "file", None))
    if looks_like_single_file(a.model):
        recs = check_single_file(a.model)
        base = a.base or infer_base(a.model, recs)
        if base is None:
            raise ValueError(f"could not tell which model {os.path.basename(a.model)} is - pass --base <diffusers repo>")
        return base, os.path.abspath(a.model), files, a.component
    return a.model, None, files, a.component


def cmd_plan(a) -> int:
    from .inspect_plan import plan_report

    print(plan_report(a.model, vram_gb=a.vram, ram_gb=a.ram, vram_reserve_gb=a.vram_reserve, ram_reserve_gb=a.ram_reserve, disk_gbps=a.disk_gbps, token=a.token, base=a.base))
    return 0


def cmd_download(a) -> int:
    from .hub import read_model_index, resolve_model_path
    from .pipeline import _denoiser_name

    repo, single, files, component = _single_file_target(a)
    skip = list(files)
    if single is not None:
        index = read_model_index(repo, revision=a.revision, token=a.token)
        skip.append(component or _denoiser_name(index, repo, exclude=files))
        print(f"{os.path.basename(single)} belongs to {repo}: downloading the rest of it (not {', '.join(skip)})")
    path = resolve_model_path(repo, revision=a.revision, token=a.token, variant=a.variant, skip_weights=skip)
    print(path)
    return 0


def _load_images(paths):
    from PIL import Image

    imgs = [Image.open(p).convert("RGB") for p in paths]
    return imgs[0] if len(imgs) == 1 else imgs


def _extra_args(items):
    kw = {}
    for item in items or []:
        k, _, v = item.partition("=")
        try:
            kw[k] = json.loads(v)
        except json.JSONDecodeError:
            kw[k] = v
    return kw


def cmd_generate(a) -> int:
    from . import generate as G
    from .pipeline import AirPipeline

    pipe = AirPipeline.from_pretrained(
        a.model,
        base=a.base,
        component=a.component,
        files=_files(a.file),
        pipeline_class=a.pipeline_class,
        dtype=a.dtype,
        device=a.device,
        vram_budget_gb=a.vram_budget,
        vram_reserve_gb=a.vram_reserve,
        ram_budget_gb=a.ram_budget,
        ram_reserve_gb=a.ram_reserve,
        profiling=a.profile,
        token=a.token,
        variant=a.variant,
        local_files_only=a.offline,
    )
    print(pipe.plan())
    kw, notes = G.call_kwargs(
        pipe, pipe.model_id, a.prompt, negative_prompt=a.negative_prompt, steps=a.steps, width=a.width, height=a.height,
        guidance=a.guidance, true_cfg=a.true_cfg, images=_load_images(a.image) if a.image else None,
        frames=a.frames, extra=_extra_args(a.extra),
    )
    for n in notes:
        print("note:", n)
    if a.preload:
        pipe.preload()
    out_dir = os.path.dirname(os.path.abspath(a.out)) or "."
    stem = os.path.splitext(os.path.basename(a.out))[0]
    G.run(pipe, kw, seed=a.seed, count=a.count, out_dir=out_dir, model_id=pipe.source, out_name=stem, fps=a.fps, cpu_generator=not a.gpu_generator)
    if a.profile or a.stats:
        pipe.print_stats()
    return 0


def cmd_ui(a) -> int:
    from .webui import serve

    return serve(port=a.port, open_browser=not a.no_browser, out_dir=a.outputs, model=a.model)


def cmd_presets(a) -> int:
    from .presets import describe

    print("Known models (any other diffusers-format repo or folder works too):\n")
    print(describe())
    return 0


def cmd_selftest(a) -> int:
    from .selftest import run_selftest

    return 0 if run_selftest(device=a.device, quick=a.quick) else 1


def cmd_info(a) -> int:
    """Hardware / library report with concrete advice (also available as `doctor`)."""
    import shutil

    from .inspect_plan import detect_vram_gb
    from .utils import GiB, MiB, fmt_bytes, hf_cache_dir, host_memory, is_rotational

    advice = []
    tot, avail = host_memory()
    print(f"python {sys.version.split()[0]} on {sys.platform}")
    print(f"RAM: {fmt_bytes(tot)} total, {fmt_bytes(avail)} available")
    versions = {}
    for mod in ("torch", "diffusers", "transformers", "safetensors", "huggingface_hub", "PIL", "numpy"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "?")
            print(f"{mod}: {versions[mod]}")
        except Exception as e:  # noqa: BLE001
            print(f"{mod}: NOT INSTALLED ({type(e).__name__})")
            advice.append(f"install {mod}: run the installer again, or pip install {mod if mod != 'PIL' else 'pillow'}")
    cache = hf_cache_dir()
    try:
        os.makedirs(cache, exist_ok=True)
        du = shutil.disk_usage(cache)
        rot = is_rotational(cache)
        kind = {True: "hard disk (HDD)", False: "SSD"}.get(rot, "unknown disk type")
        print(f"model cache: {cache}  ({fmt_bytes(du.free)} free, {kind})")
        if du.free < 60 * GiB:
            advice.append(f"only {fmt_bytes(du.free)} free where models are stored; the big models need 30-110 GB each (set HF_HOME to another drive)")
        if rot:
            advice.append("models are stored on a spinning hard disk: generation will be slow when blocks stream from disk - an SSD helps a lot")
    except Exception as e:  # noqa: BLE001
        print(f"model cache: {cache} (cannot check: {e})")
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info()
            try:
                bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:
                bf16 = p.major >= 8
            print(f"GPU: {p.name}, {fmt_bytes(total)} VRAM ({fmt_bytes(free)} free), compute {p.major}.{p.minor}, native bf16: {bf16}")
            if not bf16:
                advice.append("this GPU has no native bfloat16: models run in float16 (if a model gives black images, use --dtype fp32)")
            if total < 4 * GiB:
                advice.append("less than 4 GB of VRAM: it works, but keep image sizes moderate (e.g. 768x768)")
            from .layout import raw_layout
            from .torch_backend import TorchBackend

            be = TorchBackend("cuda")
            hb = be.alloc_host(256 * MiB)
            lay = raw_layout(hb.nbytes)
            print(f"page-locked RAM (fast copies): {'ok' if hb.registered else 'NOT available'}")
            if not hb.registered:
                advice.append("pinned memory is unavailable: copies to the GPU will be slower (update the NVIDIA driver)")
            dev = be.alloc_device(hb.nbytes)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(8):
                be.h2d(dev, hb, lay, None)
            be.synchronize()
            gbps = 8 * hb.nbytes / (time.perf_counter() - t0) / GiB
            print(f"RAM -> GPU copy speed: {gbps:.1f} GB/s")
            if gbps < 6:
                advice.append(f"RAM->GPU copies run at only {gbps:.1f} GB/s: is the GPU in a x16 slot? (laptops and x4 slots are slower)")
            be.free_host(hb)
            be.free_device(dev)
        else:
            v = detect_vram_gb()
            if v:
                print(f"CUDA not available in this Python, but nvidia-smi sees a {v:.1f} GB GPU")
                advice.append("your PyTorch is a CPU-only build: re-run the installer (or install PyTorch with CUDA from pytorch.org)")
            else:
                from .torch_backend import default_device

                d = default_device()
                print(f"no CUDA GPU; airdiffusion will use: {d}")
                if d == "cpu":
                    advice.append("no supported GPU found: everything runs on the CPU (works, but slowly)")
    except Exception as e:  # noqa: BLE001
        print(f"GPU check failed: {e}")
    if tot and tot < 16 * GiB:
        advice.append(f"{fmt_bytes(tot)} of RAM: most of a big model will stream from the SSD every step - close other programs while generating")
    if sys.platform == "win32":
        advice.append("Windows: keep the page file 'system managed' (big models briefly need it while loading)")
    if a.disk_test:
        path = a.disk_test
        size = os.path.getsize(path)
        n = min(size, 2048 * MiB)
        buf = bytearray(64 * MiB)
        t0 = time.perf_counter()
        done = 0
        with open(path, "rb", buffering=0) as f:
            while done < n:
                r = f.readinto(buf)
                if not r:
                    break
                done += r
        dt = time.perf_counter() - t0
        print(f"read {fmt_bytes(done)} of {path} at {done / dt / GiB:.2f} GB/s (OS cache may inflate repeat runs)")
    print("\nadvice:" if advice else "\nall good.")
    for x in advice:
        print("  - " + x)
    return 0


def main(argv=None) -> int:
    from . import __version__

    ap = argparse.ArgumentParser(prog="airdiffusion", description="Run full-precision diffusion models on small GPUs by streaming blocks from RAM/SSD.")
    ap.add_argument("--version", action="version", version=f"airdiffusion {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="show how a model would be split between VRAM, RAM and SSD (reads headers only)")
    p.add_argument("model")
    p.add_argument("--vram", type=float, default=None, help="GPU memory in GB (default: detect)")
    p.add_argument("--ram", type=float, default=None, help="system RAM in GB (default: detect)")
    p.add_argument("--vram-reserve", type=float, default=None)
    p.add_argument("--ram-reserve", type=float, default=None)
    p.add_argument("--disk-gbps", type=float, default=3.0, help="SSD read speed for the estimate")
    p.add_argument("--token", default=None)
    p.add_argument("--base", default=None, help="for a single .safetensors file: the diffusers repo it belongs to")
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("download", help="download the diffusers-format files streaming needs")
    p.add_argument("model", help="Hub repo id, or a single-file checkpoint (downloads the rest of its model)")
    p.add_argument("--revision", default=None)
    p.add_argument("--variant", default=None)
    p.add_argument("--token", default=None)
    _add_single_file_args(p)
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("generate", help="generate an image (or video) with a streamed pipeline")
    p.add_argument("model", help="Hub repo id, local diffusers folder, or a single .safetensors checkpoint file")
    p.add_argument("-p", "--prompt", required=True)
    p.add_argument("-n", "--negative-prompt", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--guidance", type=float, default=None, help="guidance_scale (Flux: distilled guidance)")
    p.add_argument("--true-cfg", type=float, default=None, help="true_cfg_scale (Qwen-Image family)")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--frames", type=int, default=None, help="num_frames for video pipelines")
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--image", action="append", help="input image(s) for edit / img2img pipelines")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--count", type=int, default=1, help="number of images (seed, seed+1, ...)")
    p.add_argument("--gpu-generator", action="store_true", help="draw the starting noise on the GPU (default: CPU, so seeds reproduce on every PC)")
    p.add_argument("--offline", action="store_true", help="never touch the network (the model must already be downloaded)")
    p.add_argument("--out", default="out.png")
    p.add_argument("--pipeline-class", default=None, help="override the pipeline class (e.g. QwenImageImg2ImgPipeline)")
    p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--device", default="auto", help="auto, cuda, cuda:1, xpu, mps or cpu")
    p.add_argument("--variant", default=None)
    p.add_argument("--token", default=None)
    p.add_argument("--extra", action="append", metavar="KEY=JSON", help="any other pipeline argument, e.g. --extra max_sequence_length=512")
    p.add_argument("--preload", action="store_true", help="fill VRAM/RAM caches before the first step")
    p.add_argument("--profile", action="store_true", help="exact per-pass timings (adds GPU syncs)")
    p.add_argument("--stats", action="store_true", help="print transfer statistics at the end")
    _add_memory_args(p)
    _add_single_file_args(p)
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("selftest", help="check streamed == normal outputs on tiny random models")
    p.add_argument("--device", default=None)
    p.add_argument("--quick", action="store_true")
    p.set_defaults(fn=cmd_selftest)

    for name in ("doctor", "info"):
        p = sub.add_parser(name, help="check this PC (GPU, RAM, disk, libraries) and get advice")
        p.add_argument("--disk-test", default=None, metavar="FILE", help="measure SSD read speed on a large file")
        p.set_defaults(fn=cmd_info)
    p = sub.add_parser("ui", help="start the local web UI (opens your browser)")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--outputs", default="outputs", help="folder for generated images")
    p.add_argument("--model", default=None, help="load this model right away")
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(fn=cmd_ui)
    p = sub.add_parser("presets", help="list known models and their recommended settings")
    p.set_defaults(fn=cmd_presets)

    a = ap.parse_args(argv)
    try:
        return int(a.fn(a) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except Exception as e:  # noqa: BLE001 - one readable line instead of a wall of traceback
        if os.environ.get("AIRDIFFUSION_DEBUG"):
            raise
        print(f"\nerror: {type(e).__name__}: {e}")
        hint = _hint(e)
        if hint:
            print("hint: " + hint)
        print("(set AIRDIFFUSION_DEBUG=1 for the full traceback)")
        return 1


def _hint(e: BaseException) -> str:
    m = str(e).lower()
    if isinstance(e, ImportError) and ("diffusers" in m or "transformers" in m or "no module" in m):
        return "a library is missing or too old: re-run the installer, or pip install -U diffusers transformers"
    if "gated" in m or "401" in m or "403" in m:
        return "accept the model's license on its huggingface.co page, then log in once with: hf auth login (in the airdiffusion folder: .venv\\Scripts\\hf auth login on Windows, .venv/bin/hf auth login elsewhere)"
    if "no space left" in m or "disk full" in m:
        return "the disk is full - free space or set HF_HOME to a bigger drive"
    if "out of memory" in m:
        return "try a smaller image size, or close other programs using the GPU"
    if "offline" in m or "not fully downloaded" in m:
        return "download the model once while online: python -m airdiffusion download <model>"
    if "quantized" in m or "gguf" in m or "pickle" in m:
        return "airdiffusion needs the full-precision .safetensors file (bf16 / fp16 / fp32) of the model"
    if "does not match" in m or "could not tell which model" in m:
        return "pass the diffusers repo the file belongs to with --base (see `airdiffusion presets`)"
    return ""


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
