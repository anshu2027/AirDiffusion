"""On-machine self test: streamed outputs must match normally loaded models.

Builds tiny random models of the supported families with your installed diffusers/transformers,
saves them as sharded safetensors, then runs them through the streaming engine with every tier in
use (VRAM-resident, RAM-cached and disk-streamed blocks) for several passes and compares against the
same model loaded the ordinary way. Takes a minute or two; nothing is downloaded.

    python -m airdiffusion selftest            # uses CUDA if available
    python -m airdiffusion selftest --device cpu
"""

from __future__ import annotations

import gc
import os
import tempfile
import time
import traceback
from typing import Callable, List, Tuple


class Skip(Exception):
    pass


def _first_tensor(out):
    import torch

    if isinstance(out, torch.Tensor):
        return out
    for attr in ("sample", "last_hidden_state", "images", "frames"):
        v = getattr(out, attr, None)
        if isinstance(v, torch.Tensor):
            return v
    if isinstance(out, (tuple, list)) and out:
        return _first_tensor(out[0])
    if hasattr(out, "values"):
        for v in out.values():
            if isinstance(v, torch.Tensor):
                return v
    raise TypeError(f"cannot find a tensor in {type(out)}")


def _randomize(model, seed=0, std=0.05):
    import torch

    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.is_floating_point():
                continue
            noise = torch.randn(p.shape, generator=g, dtype=torch.float32) * std
            if p.ndim == 1 and "norm" in name.lower() and name.endswith("weight"):
                noise = noise + 1.0  # keep normalisation scales around 1
            p.copy_(noise.to(p.dtype))


def _empty_cache():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _settings(device, **kw):
    from .streaming import StreamSettings

    # tiny models: treat every block as a unit, tiny embeddings as big leaves, many small reads;
    # keep the forced tiers (no autotune) so every streaming path is exercised
    base = dict(device=device, min_unit_mb=0.0, big_leaf_mb=0.002, io_chunk_mb=0.02, num_slots=2, num_staging=2, read_ahead=3, verbose=False, autotune=False, cfg_fusion="off")
    base.update(kw)
    return StreamSettings(**base)


def _force_tiers(comp, offset=0):
    from .planner import TIER_DISK, TIER_GPU, TIER_RAM

    n = len(comp.units)
    if n == 0:
        raise AssertionError("no streamable blocks were found")
    cycle = (TIER_GPU, TIER_RAM, TIER_DISK)
    comp.needs_plan = False
    comp.sched.assign_tiers([cycle[(i + offset) % 3] for i in range(n)])
    return n


def _compare(out, ref, tol, label):
    diff = (out.float().cpu() - ref.float().cpu()).abs().max().item()
    scale = ref.float().abs().max().item()
    if not scale > 0:
        raise AssertionError(f"{label}: reference output is all zeros - test is meaningless")
    if diff > tol * scale:
        raise AssertionError(f"{label}: max abs diff {diff:.3e} exceeds {tol:g} x {scale:.3e}")
    return diff / scale


def _model_case(tmp, device, name, build, inputs_fn, forward, library, dtype_name="fp32", passes=3, settings_kw=None):
    import torch

    from .loader import build_component, resolve_class
    from .streaming import StreamManager

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    if dtype == torch.bfloat16 and device == "cuda" and not torch.cuda.is_bf16_supported():
        raise Skip("GPU has no bf16")
    torch.manual_seed(0)
    try:
        ref = build()
    except Exception as e:  # noqa: BLE001
        raise Skip(f"cannot build tiny model with this library version ({type(e).__name__}: {e})")
    _randomize(ref)
    folder = os.path.join(tmp, f"{name}_{dtype_name}")
    ref.save_pretrained(folder, max_shard_size="200KB")
    ref = ref.to(device=device, dtype=dtype).eval()
    inputs = inputs_fn(device, dtype)
    try:
        with torch.no_grad():
            out_ref = _first_tensor(forward(ref, inputs)).float().cpu()
    except Exception as e:  # noqa: BLE001
        raise Skip(f"reference model itself fails here ({type(e).__name__}: {str(e)[:120]})")
    del ref
    _empty_cache()

    import json

    with open(os.path.join(folder, "config.json")) as f:
        cfg = json.load(f)
    class_name = cfg.get("_class_name") or (cfg.get("architectures") or [None])[0]
    resolve_class(library, class_name)
    mgr = StreamManager(_settings(device, **(settings_kw or {})))
    try:
        comp = build_component(folder, library, class_name, mgr, name=name, role="primary", dtype=dtype)
        n = _force_tiers(comp)
        tol = 2e-4 if dtype == torch.float32 else 3e-2
        worst = 0.0
        for p in range(passes):
            with torch.no_grad():
                out = _first_tensor(forward(comp.model, inputs))
            worst = max(worst, _compare(out, out_ref, tol, f"pass {p + 1}"))
        mgr.release_all()  # everything must reload cleanly
        with torch.no_grad():
            out = _first_tensor(forward(comp.model, inputs))
        worst = max(worst, _compare(out, out_ref, tol, "after release"))
        st = comp.stats()
        if st["sync_loads"] > n * 2 + 3:
            raise AssertionError(f"prefetching ineffective: {st['sync_loads']} synchronous loads")
        return f"{n} blocks {st['tiers']}, rel. diff {worst:.1e}"
    finally:
        mgr.close()


# --------------------------------------------------------------------------------- families
def _diffusers_cases():
    import torch

    cases = []

    def flux():
        from diffusers import FluxTransformer2DModel

        return FluxTransformer2DModel(patch_size=1, in_channels=4, num_layers=2, num_single_layers=3, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32, pooled_projection_dim=32, axes_dims_rope=[4, 4, 8])

    def flux_inputs(device, dtype):
        g = torch.Generator().manual_seed(1)
        r = lambda *s: torch.randn(*s, generator=g).to(device, dtype)
        return dict(hidden_states=r(1, 16, 4), encoder_hidden_states=r(1, 24, 32), pooled_projections=r(1, 32), img_ids=r(16, 3), txt_ids=r(24, 3), timestep=torch.tensor([1.0]).to(device, dtype), guidance=None, return_dict=False)

    cases.append(("Flux.1 transformer", flux, flux_inputs))

    def qwen():
        from diffusers import QwenImageTransformer2DModel

        return QwenImageTransformer2DModel(patch_size=2, in_channels=16, out_channels=4, num_layers=4, attention_head_dim=16, num_attention_heads=4, joint_attention_dim=16, guidance_embeds=False, axes_dims_rope=(8, 4, 4))

    def qwen_inputs(device, dtype):
        g = torch.Generator().manual_seed(2)
        r = lambda *s: torch.randn(*s, generator=g).to(device, dtype)
        return dict(hidden_states=r(1, 16, 16), encoder_hidden_states=r(1, 8, 16), encoder_hidden_states_mask=torch.ones(1, 8, dtype=torch.long, device=device), timestep=torch.tensor([0.5], device=device, dtype=dtype), img_shapes=[(1, 4, 4)], return_dict=False)

    cases.append(("Qwen-Image transformer", qwen, qwen_inputs))

    def sd3():
        from diffusers import SD3Transformer2DModel

        return SD3Transformer2DModel(sample_size=32, patch_size=1, in_channels=4, num_layers=4, attention_head_dim=8, num_attention_heads=4, caption_projection_dim=32, joint_attention_dim=32, pooled_projection_dim=64, out_channels=4, pos_embed_max_size=96)

    def sd3_inputs(device, dtype):
        g = torch.Generator().manual_seed(3)
        r = lambda *s: torch.randn(*s, generator=g).to(device, dtype)
        return dict(hidden_states=r(1, 4, 16, 16), encoder_hidden_states=r(1, 20, 32), pooled_projections=r(1, 64), timestep=torch.tensor([500], device=device), return_dict=False)

    cases.append(("SD3 transformer", sd3, sd3_inputs))

    def qwen21():
        from diffusers import QwenImage21Transformer2DModel

        return QwenImage21Transformer2DModel(patch_size=1, in_channels=4, out_channels=4, num_layers=3, attention_head_dim=16, num_attention_heads=2, context_in_dim=8, mlp_ratio=2, axes_dims_rope=(4, 6, 6))

    def qwen21_inputs(device, dtype):
        g = torch.Generator().manual_seed(4)
        r = lambda *s: torch.randn(*s, generator=g).to(device, dtype)
        mask = torch.zeros(1, 4 + 1, dtype=torch.bool, device=device)
        mask[:, 4:] = True
        return dict(hidden_states=r(1, 4, 4), encoder_hidden_states=r(1, 4, 8), encoder_hidden_states_mask=torch.ones(1, 4, dtype=torch.long, device=device), timestep=torch.tensor([1.0], device=device, dtype=dtype), img_shapes=[[(1, 2, 2)]], img_mask=mask, return_dict=False)

    cases.append(("Qwen-Image 2.1 transformer", qwen21, qwen21_inputs))

    def flux2():
        from diffusers import Flux2Transformer2DModel

        return Flux2Transformer2DModel(patch_size=1, in_channels=4, num_layers=2, num_single_layers=2, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32, timestep_guidance_channels=256, axes_dims_rope=[4, 4, 4, 4])

    def flux2_inputs(device, dtype):
        g = torch.Generator().manual_seed(5)
        r = lambda *s: torch.randn(*s, generator=g).to(device, dtype)
        img_ids = torch.cartesian_prod(torch.arange(1), torch.arange(4), torch.arange(4), torch.arange(1)).unsqueeze(0).to(device)
        txt_ids = torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(12)).unsqueeze(0).to(device)
        return dict(hidden_states=r(1, 16, 4), encoder_hidden_states=r(1, 12, 32), img_ids=img_ids, txt_ids=txt_ids, timestep=torch.tensor([1.0], device=device, dtype=dtype), guidance=torch.tensor([1.0], device=device, dtype=dtype), return_dict=False)

    cases.append(("FLUX.2 transformer", flux2, flux2_inputs))
    return cases


def _transformers_cases():
    import torch

    cases = []

    def t5():
        from transformers import T5Config, T5EncoderModel

        return T5EncoderModel(T5Config(vocab_size=99, d_model=32, d_kv=8, d_ff=37, num_layers=3, num_heads=4, relative_attention_num_buckets=8, dropout_rate=0.0, feed_forward_proj="gated-gelu", pad_token_id=0, eos_token_id=1, decoder_start_token_id=0))

    def ids_inputs(n):
        def f(device, dtype):
            return dict(input_ids=torch.randint(3, 99, (1, n), generator=torch.Generator().manual_seed(n)).to(device))

        return f

    cases.append(("T5 encoder", t5, ids_inputs(12)))

    def clip():
        from transformers import CLIPTextConfig, CLIPTextModel

        return CLIPTextModel(CLIPTextConfig(vocab_size=99, hidden_size=32, intermediate_size=37, num_hidden_layers=3, num_attention_heads=4, max_position_embeddings=77, projection_dim=32, bos_token_id=0, eos_token_id=2, pad_token_id=1))

    cases.append(("CLIP text encoder", clip, ids_inputs(10)))

    def qwen25vl():
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

        vision = dict(depth=2, in_chans=3, hidden_act="silu", intermediate_size=32, out_hidden_size=32, hidden_size=32, num_heads=4, patch_size=14, spatial_patch_size=14, spatial_merge_size=1, temporal_patch_size=2, tokens_per_second=1)
        text = dict(hidden_size=32, intermediate_size=37, num_attention_heads=4, num_hidden_layers=3, num_key_value_heads=2, vocab_size=99, max_position_embeddings=512, rope_theta=10000, tie_word_embeddings=True, bos_token_id=0, eos_token_id=1, pad_token_id=2)
        errors = []
        for attempt in (
            lambda: Qwen2_5_VLConfig(text_config=dict(text, rope_parameters={"type": "mrope", "mrope_section": [2, 1, 1]}), vision_config=vision, vision_start_token_id=3, image_token_id=4, video_token_id=5),
            lambda: Qwen2_5_VLConfig(**text, rope_scaling={"type": "mrope", "mrope_section": [2, 1, 1]}, vision_config=vision, vision_start_token_id=3, image_token_id=4, video_token_id=5),
        ):
            try:
                return Qwen2_5_VLForConditionalGeneration(attempt())
            except Exception as e:  # noqa: BLE001
                errors.append(str(e)[:80])
        raise RuntimeError("; ".join(errors))

    cases.append(("Qwen2.5-VL text encoder (tied embeddings)", qwen25vl, ids_inputs(9)))
    return cases


def _te_forward(model, inputs):
    out = model(**inputs, output_hidden_states=True)
    hs = getattr(out, "hidden_states", None)
    return hs[-1] if hs is not None else _first_tensor(out)


def _dit_forward(model, inputs):
    return model(**inputs)


def _fusion_case(tmp, device):
    """Batched prompt/negative passes on the real Qwen-Image transformer (different prompt lengths)."""
    import torch

    from diffusers import QwenImageTransformer2DModel

    from .loader import build_component
    from .streaming import StreamManager

    torch.manual_seed(0)
    tr = QwenImageTransformer2DModel(patch_size=2, in_channels=16, out_channels=4, num_layers=4, attention_head_dim=16, num_attention_heads=4, joint_attention_dim=16, guidance_embeds=False, axes_dims_rope=(8, 4, 4))
    _randomize(tr, 4)
    folder = os.path.join(tmp, "qwen_fusion")
    tr.save_pretrained(folder, max_shard_size="200KB")
    tr = tr.to(device).eval()
    g = torch.Generator().manual_seed(3)
    r = lambda *s: torch.randn(*s, generator=g).to(device)
    lat0, cond, unc = r(1, 16, 16), r(1, 11, 16), r(1, 6, 16)
    umask = torch.ones(1, 6, dtype=torch.long, device=device)
    umask[:, -2:] = 0

    def loop(m):
        lat = lat0.clone()
        with torch.no_grad():
            for i in range(4):
                t = torch.tensor([1.0 - i / 4], device=device)
                a = m(hidden_states=lat, timestep=t * 1.0, encoder_hidden_states=cond, encoder_hidden_states_mask=None, img_shapes=[(1, 4, 4)], return_dict=False)[0]
                b = m(hidden_states=lat, timestep=t * 1.0, encoder_hidden_states=unc, encoder_hidden_states_mask=umask, img_shapes=[(1, 4, 4)], return_dict=False)[0]
                lat = lat - (b + 4.0 * (a - b)) * 0.1
        return lat.float().cpu()

    ref = loop(tr)
    del tr
    _empty_cache()
    mgr = StreamManager(_settings(device, cfg_fusion="on"))
    try:
        comp = build_component(folder, "diffusers", "QwenImageTransformer2DModel", mgr, name="transformer", role="primary", dtype=torch.float32)
        _force_tiers(comp)
        d = _compare(loop(comp.model), ref, 2e-3, "batched guidance")
        f = comp.fusion
        if not (f.enabled and f.fused >= 2):
            raise AssertionError(f"guidance batching did not engage ({f.reason or 'no pair learned'})")
        return f"prompt + negative prompt batched in {f.fused} of 4 steps, rel. diff {d:.1e}"
    finally:
        mgr.close()


def _manager_case(tmp, device):
    """A text encoder and a transformer sharing one manager, called alternately."""
    import torch

    from .loader import build_component
    from .streaming import StreamManager

    from transformers import T5Config, T5EncoderModel
    from diffusers import FluxTransformer2DModel

    torch.manual_seed(0)
    te = T5EncoderModel(T5Config(vocab_size=99, d_model=32, d_kv=8, d_ff=37, num_layers=3, num_heads=4, relative_attention_num_buckets=8, dropout_rate=0.0, feed_forward_proj="gated-gelu", pad_token_id=0, eos_token_id=1, decoder_start_token_id=0))
    tr = FluxTransformer2DModel(patch_size=1, in_channels=4, num_layers=2, num_single_layers=2, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32, pooled_projection_dim=32, axes_dims_rope=[4, 4, 8])
    _randomize(te, 1)
    _randomize(tr, 2)
    te.save_pretrained(os.path.join(tmp, "m_te"), max_shard_size="200KB")
    tr.save_pretrained(os.path.join(tmp, "m_tr"), max_shard_size="200KB")
    te, tr = te.to(device).eval(), tr.to(device).eval()
    ids = torch.randint(3, 99, (1, 24), generator=torch.Generator().manual_seed(0)).to(device)
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g).to(device)
    lat, pooled, img_ids, txt_ids = r(1, 16, 4), r(1, 32), r(16, 3), r(24, 3)

    def run(te_m, tr_m):
        with torch.no_grad():
            h = te_m(input_ids=ids).last_hidden_state
            outs = [tr_m(hidden_states=lat, encoder_hidden_states=h, pooled_projections=pooled, img_ids=img_ids, txt_ids=txt_ids, timestep=torch.tensor([t], device=device), return_dict=False)[0] for t in (1.0, 0.6, 0.2)]
        return torch.stack(outs).float().cpu()

    ref = run(te, tr)
    del te, tr
    _empty_cache()
    mgr = StreamManager(_settings(device))
    try:
        cte = build_component(os.path.join(tmp, "m_te"), "transformers", "T5EncoderModel", mgr, name="text_encoder", role="secondary", dtype=torch.float32)
        ctr = build_component(os.path.join(tmp, "m_tr"), "diffusers", "FluxTransformer2DModel", mgr, name="transformer", role="primary", dtype=torch.float32)
        _force_tiers(ctr, 1)
        worst = 0.0
        for rep in range(3):
            if rep == 1:
                mgr.release_all()
            worst = max(worst, _compare(run(cte.model, ctr.model), ref, 2e-4, f"round {rep + 1}"))
        return f"text encoder <-> transformer switching ok, rel. diff {worst:.1e}"
    finally:
        mgr.close()


def _pipeline_case(tmp, device):
    """End-to-end FluxPipeline: AirPipeline (streamed transformer) vs a normal pipeline."""
    import torch

    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel

    from .pipeline import AirPipeline

    torch.manual_seed(0)
    tr = FluxTransformer2DModel(patch_size=1, in_channels=4, num_layers=2, num_single_layers=3, attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32, pooled_projection_dim=32, axes_dims_rope=[4, 4, 8])
    _randomize(tr, 3)
    vae = AutoencoderKL(sample_size=32, in_channels=3, out_channels=3, block_out_channels=(4,), layers_per_block=1, latent_channels=1, norm_num_groups=1, use_quant_conv=False, use_post_quant_conv=False, shift_factor=0.0609, scaling_factor=1.5035)
    pipe = FluxPipeline(scheduler=FlowMatchEulerDiscreteScheduler(), vae=vae, text_encoder=None, tokenizer=None, text_encoder_2=None, tokenizer_2=None, transformer=tr)
    folder = os.path.join(tmp, "flux_pipe")
    pipe.save_pretrained(folder)
    g = torch.Generator().manual_seed(7)
    pe = torch.randn(1, 24, 32, generator=g).to(device)
    pp = torch.randn(1, 32, generator=g).to(device)

    def call(p):
        return p(prompt_embeds=pe, pooled_prompt_embeds=pp, num_inference_steps=4, guidance_scale=3.5, height=32, width=32, output_type="pt", generator=torch.Generator(device="cpu").manual_seed(0)).images

    pipe = pipe.to(device)
    with torch.no_grad():
        ref = call(pipe).float().cpu()
    del pipe
    _empty_cache()
    air = AirPipeline.from_pretrained(folder, dtype="fp32", device=device, stream=["transformer"], verbose=False, vae_tiling=False, settings=_settings(device))
    try:
        _force_tiers(air.streamed["transformer"], 2)
        out = call(air)
        d = _compare(out, ref, 2e-4, "pipeline output")
        st = air.streamed["transformer"].stats()
        return f"AirPipeline matches FluxPipeline over {st['passes']} transformer passes, rel. diff {d:.1e}"
    finally:
        air.close()


def _single_file_case(tmp, device, traced: bool):
    """A Qwen-Image transformer from one .safetensors file, as ComfyUI stores it (names behind
    "model.diffusion_model."), or in an "original" layout (fused q/k/v, swapped scale/shift) that a
    conversion function undoes - traced on meta tensors, so nothing is loaded or copied."""
    import torch

    from .loader import build_component
    from .singlefile import map_single_file
    from .streaming import StreamedComponent, StreamManager

    try:
        from safetensors.torch import save_file

        name, build, inputs_fn = next(c for c in _diffusers_cases() if c[0] == "Qwen-Image transformer")
        torch.manual_seed(0)
        ref = build()
    except Exception as e:  # noqa: BLE001
        raise Skip(f"cannot build the tiny Qwen-Image model here ({type(e).__name__}: {e})")
    _randomize(ref, seed=7)
    folder = os.path.join(tmp, "qwen_config")
    ref.save_pretrained(folder)
    for n in os.listdir(folder):  # keep only the config: the weights must come from the single file
        if n.endswith(".safetensors"):
            os.remove(os.path.join(folder, n))
    pfx = "model.diffusion_model."
    sd = {k: v.detach().contiguous() for k, v in ref.state_dict().items()}
    out = {}
    for k, v in sd.items():
        if traced and ".attn.to_q." in k:
            kind = k.rsplit(".", 1)[1]
            b = k.split(".attn.to_q.")[0]
            out[pfx + f"{b}.attn.to_qkv.{kind}"] = torch.cat([sd[f"{b}.attn.to_q.{kind}"], sd[f"{b}.attn.to_k.{kind}"], sd[f"{b}.attn.to_v.{kind}"]]).contiguous()
        elif traced and (".attn.to_k." in k or ".attn.to_v." in k):
            continue
        elif traced and k.startswith("norm_out.linear."):
            scale, shift = v.chunk(2, dim=0)
            out[pfx + k] = torch.cat([shift, scale]).contiguous()
        else:
            out[pfx + k] = v
    path = os.path.join(tmp, "qwen_image_tiny.safetensors")
    save_file(out, path)

    def convert(checkpoint, **kwargs):
        res = {}
        for k in list(checkpoint):
            v = checkpoint.pop(k)
            k = k[len(pfx):] if k.startswith(pfx) else k
            if ".attn.to_qkv." in k:
                q, kk, vv = torch.chunk(v, 3, dim=0)
                res[k.replace("to_qkv", "to_q")] = torch.cat([q])
                res[k.replace("to_qkv", "to_k")] = torch.cat([kk])
                res[k.replace("to_qkv", "to_v")] = vv
            elif k.startswith("norm_out.linear."):
                shift, scale = v.chunk(2, dim=0)
                res[k] = torch.cat([scale, shift], dim=0)
            else:
                res[k] = v
        return res

    ref = ref.to(device).eval()
    inputs = inputs_fn(device, torch.float32)
    with torch.no_grad():
        want = _first_tensor(_dit_forward(ref, inputs)).float().cpu()
    del ref
    _empty_cache()
    mgr = StreamManager(_settings(device))
    try:
        if traced:
            import diffusers

            cls = diffusers.QwenImageTransformer2DModel
            with __import__("airdiffusion.loader", fromlist=["empty_weights"]).empty_weights():
                model = cls.from_config(cls.load_config(folder))
            m = map_single_file(path, model, converter=convert, cache_dir=os.path.join(tmp, "cache"))
            if not (m.converted and m.cached == 2 and m.direct == len(m.records) - 2):
                raise AssertionError(f"expected everything but norm_out zero-copy, got {m.describe(path)}")
            comp = StreamedComponent("transformer", model, m.records, mgr, role="primary", compute_dtype=torch.float32, float_buffer_dtype=torch.float32)
        else:
            comp = build_component(folder, "diffusers", "QwenImageTransformer2DModel", mgr, name="transformer", role="primary", dtype=torch.float32, single_file=path)
        n = _force_tiers(comp)
        worst = 0.0
        for p in range(2):
            with torch.no_grad():
                got = _first_tensor(_dit_forward(comp.model, inputs))
            worst = max(worst, _compare(got, want, 2e-4, f"pass {p + 1}"))
        return f"{n} blocks streamed from one file{' (converted while tracing)' if traced else ''}, rel. diff {worst:.1e}"
    finally:
        mgr.close()


def run_selftest(device=None, quick: bool = False) -> bool:
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"airdiffusion self-test on {device} (torch {torch.__version__})")
    for mod in ("diffusers", "transformers"):
        try:
            print(f"  {mod} {__import__(mod).__version__}")
        except Exception as e:  # noqa: BLE001
            print(f"  {mod}: missing ({e})")
    jobs: List[Tuple[str, Callable]] = []
    try:
        for name, build, inp in _diffusers_cases():
            jobs.append((f"{name} [fp32]", lambda tmp, n=name, b=build, i=inp: _model_case(tmp, device, n.split()[0], b, i, _dit_forward, "diffusers", "fp32")))
            if not quick:
                jobs.append((f"{name} [bf16 from fp32 file]", lambda tmp, n=name, b=build, i=inp: _model_case(tmp, device, n.split()[0], b, i, _dit_forward, "diffusers", "bf16")))
    except ImportError as e:
        print(f"  diffusers cases unavailable: {e}")
    try:
        for name, build, inp in _transformers_cases():
            jobs.append((f"{name} [fp32]", lambda tmp, n=name, b=build, i=inp: _model_case(tmp, device, n.split()[0], b, i, _te_forward, "transformers", "fp32")))
    except ImportError as e:
        print(f"  transformers cases unavailable: {e}")
    try:
        name, build, inp = next(c for c in _diffusers_cases() if c[0].startswith("Flux.1"))
        jobs.append(("Flux.1 transformer [blocks split into sub-modules]", lambda tmp: _model_case(tmp, device, "Flux-split", build, inp, _dit_forward, "diffusers", "fp32", settings_kw={"max_unit_mb": 0.004})))
        name, build, inp = next(c for c in _diffusers_cases() if c[0].startswith("Qwen-Image transformer"))
        jobs.append(("Qwen-Image transformer [blocks split into sub-modules]", lambda tmp: _model_case(tmp, device, "Qwen-split", build, inp, _dit_forward, "diffusers", "fp32", settings_kw={"max_unit_mb": 0.004})))
        jobs.append(("Qwen-Image guidance batching", lambda tmp: _fusion_case(tmp, device)))
    except (ImportError, StopIteration) as e:
        print(f"  extra diffusers cases unavailable: {e}")
    jobs.append(("Qwen-Image transformer from a ComfyUI-style single file", lambda tmp: _single_file_case(tmp, device, traced=False)))
    jobs.append(("single file in an original layout, converted on meta tensors", lambda tmp: _single_file_case(tmp, device, traced=True)))
    jobs.append(("text encoder + transformer in one manager", lambda tmp: _manager_case(tmp, device)))
    jobs.append(("FluxPipeline end-to-end via AirPipeline", lambda tmp: _pipeline_case(tmp, device)))

    results = []
    with tempfile.TemporaryDirectory(prefix="airdiffusion_selftest_") as tmp:
        for i, (label, fn) in enumerate(jobs):
            t0 = time.time()
            sub = os.path.join(tmp, f"case{i}")
            os.makedirs(sub)
            try:
                msg = fn(sub)
                status = "PASS"
            except Skip as e:
                status, msg = "SKIP", str(e)
            except Exception as e:  # noqa: BLE001
                status, msg = "FAIL", f"{type(e).__name__}: {e}"
                tb = traceback.format_exc().strip().splitlines()
                msg += "\n        " + "\n        ".join(tb[-6:])
            results.append((label, status, msg))
            print(f"  [{status}] {label} ({time.time() - t0:.1f}s): {msg}")
            _empty_cache()
    n_fail = sum(1 for _, s, _ in results if s == "FAIL")
    n_pass = sum(1 for _, s, _ in results if s == "PASS")
    print(f"\n{n_pass} passed, {n_fail} failed, {len(results) - n_pass - n_fail} skipped")
    if n_fail:
        print("Please report the FAIL lines above - streaming must give the same result as normal loading.")
    return n_fail == 0
