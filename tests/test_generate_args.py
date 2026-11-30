"""Pipeline arguments built from user input + presets (no torch needed)."""

from __future__ import annotations

import types

from airdiffusion import generate as G
from airdiffusion.presets import PRESETS, describe, preset_for


class FakeAir:
    def __init__(self, params, vae_scale_factor=8):
        self.pipe = types.SimpleNamespace(vae_scale_factor=vae_scale_factor)
        self._params = params

    def call_signature(self):
        return self._params


QWEN21 = ["prompt", "image", "negative_prompt", "true_cfg_scale", "height", "width", "num_inference_steps", "use_kv_cache"]


def test_qwen_image_21_sizes_are_multiples_of_32():
    air = FakeAir(QWEN21, vae_scale_factor=16)
    assert G.size_multiple(air) == 32
    kw, notes = G.call_kwargs(air, "Qwen/Qwen-Image-2.1", "a cat", width=1000, height=1500)
    assert kw["width"] % 32 == 0 and kw["height"] % 32 == 0 and (kw["width"], kw["height"]) == (992, 1504)
    assert any("multiples of 32" in n for n in notes)
    kw, notes = G.call_kwargs(air, "Qwen/Qwen-Image-2.1", "a cat", width=1024, height=1024)
    assert (kw["width"], kw["height"]) == (1024, 1024) and not notes


def test_other_models_keep_multiples_of_16():
    air = FakeAir(["prompt", "height", "width", "num_inference_steps", "guidance_scale"], vae_scale_factor=8)
    assert G.size_multiple(air) == 16
    kw, _ = G.call_kwargs(air, "black-forest-labs/FLUX.1-dev", "a cat", width=1010, height=1010)
    assert (kw["width"], kw["height"]) == (1008, 1008)
    assert G.size_multiple(FakeAir([], vae_scale_factor=None)) == 16


def test_qwen_image_21_presets():
    air = FakeAir(QWEN21, vae_scale_factor=16)
    kw, _ = G.call_kwargs(air, "Qwen/Qwen-Image-2.1", "a cat")
    assert kw == {"prompt": "a cat", "num_inference_steps": 40, "width": 1024, "height": 1024}
    kw, _ = G.call_kwargs(air, "Qwen/Qwen-Image-2.1-Turbo", "a cat", images=["IMG"])
    assert kw["num_inference_steps"] == 8 and kw["image"] == "IMG" and "width" not in kw  # editing: size from the image
    assert preset_for("C:/models/Qwen-Image-2.1-Turbo") is PRESETS["Qwen/Qwen-Image-2.1-Turbo"]
    assert preset_for("E:\\tools\\airdiffusion\\models\\Qwen-Image-2.1-Turbo") is PRESETS["Qwen/Qwen-Image-2.1-Turbo"]  # Windows folder
    assert preset_for("E:\\tools\\airdiffusion\\models\\Qwen-Image-2.1\\") is PRESETS["Qwen/Qwen-Image-2.1"]
    assert preset_for("/models/qwen-image-2.1") is PRESETS["Qwen/Qwen-Image-2.1"]
    assert preset_for("Qwen/Qwen-Image-2.1") is not PRESETS["Qwen/Qwen-Image"]
    assert "Qwen/Qwen-Image-2.1-Turbo" in describe()


def test_every_preset_names_its_license_and_page():
    from airdiffusion.presets import model_page, preset_name

    for k, v in PRESETS.items():
        assert v["license"] and isinstance(v.get("gated"), bool) and v["note"], k
        assert model_page(k) == "https://huggingface.co/" + k
        rule = v.get("images")
        if rule is not None:
            assert 0 <= rule["min"] <= rule["best"] <= rule["max"] <= 10, k
        if v["kind"] == "edit":
            assert rule and rule["min"] >= 1, k
    assert PRESETS["Qwen/Qwen-Image-Edit"]["images"]["max"] == 1
    assert "Research" in PRESETS["Qwen/Qwen-Image-2.1-Turbo"]["license"]
    assert preset_name(None) is None and preset_name("") is None and preset_for(123) is None
    assert preset_name("C:\\models\\qwen-image-edit-2511") == "Qwen/Qwen-Image-Edit-2511"
    assert "license:" in describe()
