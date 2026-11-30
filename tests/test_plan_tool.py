import json
import os

import numpy as np

from airdiffusion.inspect_plan import group_blocks, plan_report
from airdiffusion.st_index import index_folder, write_safetensors


def _fake_pipeline(root, n_blocks=8, block_mb=8):
    os.makedirs(os.path.join(root, "transformer"))
    os.makedirs(os.path.join(root, "text_encoder"))
    os.makedirs(os.path.join(root, "vae"))
    elems = block_mb * 1024 * 1024 // 2
    t = {}
    for b in range(n_blocks):
        t[f"transformer_blocks.{b}.attn.to_q.weight"] = ("BF16", (elems // 2,), b"\0" * (elems // 2 * 2))
        t[f"transformer_blocks.{b}.ff.net.0.proj.weight"] = ("BF16", (elems // 2,), b"\0" * (elems // 2 * 2))
    t["proj_out.weight"] = ("BF16", (64, 64), b"\0" * (64 * 64 * 2))
    write_safetensors(os.path.join(root, "transformer", "diffusion_pytorch_model.safetensors"), t)
    te = {f"encoder.block.{i}.layer.0.SelfAttention.q.weight": ("BF16", (elems,), b"\0" * (elems * 2)) for i in range(3)}
    te["shared.weight"] = ("BF16", (40 * 1024 * 1024,), b"\0" * (80 * 1024 * 1024))
    write_safetensors(os.path.join(root, "text_encoder", "model.safetensors"), te)
    write_safetensors(os.path.join(root, "vae", "diffusion_pytorch_model.safetensors"), {"decoder.conv.weight": ("F32", (16,), b"\0" * 64)})
    with open(os.path.join(root, "model_index.json"), "w") as f:
        json.dump({"_class_name": "FakePipeline", "transformer": ["diffusers", "X"], "text_encoder": ["transformers", "T5EncoderModel"], "vae": ["diffusers", "AutoencoderKL"], "scheduler": ["diffusers", "S"]}, f)


def test_group_blocks(tmp_path):
    _fake_pipeline(str(tmp_path))
    blocks, res = group_blocks(index_folder(os.path.join(tmp_path, "transformer")))
    assert [b for b, _ in blocks] == [f"transformer_blocks.{i}" for i in range(8)]
    blocks, res = group_blocks(index_folder(os.path.join(tmp_path, "text_encoder")))
    names = [b for b, _ in blocks]
    assert "shared" in names and "encoder.block.0" in names


def test_plan_report_runs(tmp_path):
    _fake_pipeline(str(tmp_path), n_blocks=8, block_mb=8)
    txt = plan_report(str(tmp_path), vram_gb=12, ram_gb=32)
    assert "transformer" in txt and "blocks" in txt
