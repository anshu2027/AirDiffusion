"""Hub downloads for single-file checkpoints (fake huggingface_hub), HDD detection, CLI helpers."""

from __future__ import annotations

import json
import os
import sys
import types
from fnmatch import fnmatch

import numpy as np
import pytest

from airdiffusion import hub
from airdiffusion.st_index import write_safetensors

GB = 1_000_000_000

REPO_FILES = {
    "model_index.json": 400,
    "scheduler/scheduler_config.json": 300,
    "tokenizer/vocab.json": 3_000_000,
    "transformer/config.json": 500,
    "transformer/diffusion_pytorch_model.safetensors.index.json": 200_000,
    **{f"transformer/diffusion_pytorch_model-0000{i}-of-00009.safetensors": 4_600_000_000 for i in range(1, 10)},
    "text_encoder/config.json": 900,
    **{f"text_encoder/model-0000{i}-of-00004.safetensors": 4_150_000_000 for i in range(1, 5)},
    "vae/config.json": 700,
    "vae/diffusion_pytorch_model.safetensors": 254_000_000,
    "qwen_image_bf16.safetensors": 40_900_000_000,  # a root single file some repos ship
}
INDEX = {
    "_class_name": "QwenImagePipeline",
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"],
    "tokenizer": ["transformers", "Qwen2Tokenizer"],
    "transformer": ["diffusers", "QwenImageTransformer2DModel"],
    "vae": ["diffusers", "AutoencoderKLQwenImage"],
}


class LocalEntryNotFoundError(Exception):
    pass


class EntryNotFoundError(Exception):
    pass


def fake_hub(tmp_path, cached=False):
    m = types.ModuleType("huggingface_hub")
    m.calls = []
    root = tmp_path / "snap"

    def materialize(allow, ignore):
        os.makedirs(root, exist_ok=True)
        got = []
        for name in REPO_FILES:
            if allow and not any(fnmatch(name, a) for a in allow):
                continue
            if ignore and any(fnmatch(name, i) for i in ignore):
                continue
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            if name == "model_index.json":
                p.write_text(json.dumps(INDEX))
            elif name.endswith(".safetensors"):
                write_safetensors(str(p), {"w": ("F32", (1,), b"\0\0\0\0")})
            else:
                p.write_text("{}")
            got.append(name)
        return got

    def snapshot_download(repo, revision=None, token=None, cache_dir=None, local_files_only=False, allow_patterns=None, ignore_patterns=None):
        m.calls.append(("snapshot", local_files_only, list(allow_patterns or []), list(ignore_patterns or [])))
        if local_files_only and not cached:
            raise LocalEntryNotFoundError("not cached")
        m.downloaded = materialize(allow_patterns, ignore_patterns)
        return str(root)

    def hf_hub_download(repo, filename, revision=None, token=None, cache_dir=None, local_files_only=False):
        m.calls.append(("file", filename, local_files_only))
        if local_files_only and not cached:
            raise LocalEntryNotFoundError("not cached")
        if filename not in REPO_FILES:
            raise EntryNotFoundError("404 Client Error: Entry Not Found")
        p = tmp_path / "files" / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(INDEX))
        return str(p)

    class HfApi:
        def model_info(self, repo, revision=None, token=None, files_metadata=False):
            sib = [types.SimpleNamespace(rfilename=k, size=v) for k, v in REPO_FILES.items()]
            return types.SimpleNamespace(siblings=sib)

    m.snapshot_download = snapshot_download
    m.hf_hub_download = hf_hub_download
    m.HfApi = HfApi
    m.try_to_load_from_cache = lambda *a, **k: None
    return m


def test_single_file_download_skips_the_replaced_weights(tmp_path, monkeypatch):
    fh = fake_hub(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fh)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    seen = {}

    def du(p):
        seen["asked"] = True
        return types.SimpleNamespace(free=40 * GB)  # enough for TE + VAE, not for another transformer

    monkeypatch.setattr("shutil.disk_usage", du)
    path = hub.resolve_model_path("Qwen/Qwen-Image", cache_dir=str(tmp_path / "hf"), skip_weights=["transformer"])
    assert seen["asked"]
    names = set(fh.downloaded)
    assert "transformer/config.json" in names
    assert not any(n.startswith("transformer/") and n.endswith((".safetensors", ".safetensors.index.json")) for n in names)
    assert any(n.startswith("text_encoder/") and n.endswith(".safetensors") for n in names)
    assert "qwen_image_bf16.safetensors" not in names  # root single files are never fetched
    assert hub._looks_complete(path, skip_weights=["transformer"])
    assert not hub._looks_complete(path)  # without the skip the snapshot is missing the transformer

    # the same request without the skip does not fit on this disk: a clear error before downloading
    fh2 = fake_hub(tmp_path / "b")
    monkeypatch.setitem(sys.modules, "huggingface_hub", fh2)
    with pytest.raises(RuntimeError, match="more disk space"):
        hub.resolve_model_path("Qwen/Qwen-Image", cache_dir=str(tmp_path / "hf2"))


def test_read_model_index_local_cached_and_errors(tmp_path, monkeypatch):
    folder = tmp_path / "pipe"
    folder.mkdir()
    (folder / "model_index.json").write_text(json.dumps(INDEX))
    assert hub.read_model_index(str(folder))["transformer"][1] == "QwenImageTransformer2DModel"
    with pytest.raises(FileNotFoundError, match="model_index.json"):
        hub.read_model_index(str(tmp_path))
    fh = fake_hub(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fh)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert hub.read_model_index("Qwen/Qwen-Image")["_class_name"] == "QwenImagePipeline"
    assert [c[2] for c in fh.calls if c[0] == "file"] == [True, False]  # cache first, then network
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match="offline"):
        hub.read_model_index("Qwen/Qwen-Image")


def test_friendly_hub_errors():
    class RepositoryNotFoundError(Exception):
        pass

    class HfHubHTTPError(Exception):
        pass

    with pytest.raises(RuntimeError, match="not a diffusers pipeline repository"):
        hub._raise_friendly("Comfy-Org/Qwen-Image_ComfyUI", EntryNotFoundError("404 Entry Not Found"))
    with pytest.raises(RuntimeError, match="check the spelling"):
        hub._raise_friendly("Qwen/Qwen-Imagee", RepositoryNotFoundError("404"))
    with pytest.raises(RuntimeError, match="gated"):
        hub._raise_friendly("black-forest-labs/FLUX.1-dev", HfHubHTTPError("401 Client Error"))
    hub._raise_friendly("x/y", ValueError("something else"))  # unknown errors pass through


def _fake_sys(tmp_path, file_path, disk="sda", partition=True, rotational="1", vendor="ATA", model="ST2000DM008-2FR1"):
    st = os.stat(file_path)
    sysroot = tmp_path / "sys"
    dev = sysroot / "devices" / "pci0000:00" / "block" / disk
    (dev / "queue").mkdir(parents=True)
    (dev / "queue" / "rotational").write_text(rotational + "\n")
    (dev / "device").mkdir()
    (dev / "device" / "vendor").write_text(vendor + "\n")
    (dev / "device" / "model").write_text(model + "\n")
    target = dev
    if partition:
        target = dev / (disk + "1")
        target.mkdir()
    (sysroot / "dev" / "block").mkdir(parents=True)
    os.symlink(target, sysroot / "dev" / "block" / f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}")
    return str(sysroot)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sysfs")
@pytest.mark.parametrize(
    "kw,want",
    [
        (dict(), True),
        (dict(partition=False), True),
        (dict(rotational="0"), False),
        (dict(vendor="QEMU", model="QEMU HARDDISK"), None),
        (dict(vendor="Msft", model="Virtual Disk"), None),  # WSL2 / Hyper-V
        (dict(disk="vda", vendor="0x1af4", model=""), None),  # virtio
    ],
)
def test_hdd_detection_ignores_virtual_disks(tmp_path, kw, want):
    from airdiffusion.utils import is_rotational

    f = tmp_path / "model.safetensors"
    f.write_bytes(b"x")
    sysroot = _fake_sys(tmp_path, str(f), **kw)
    assert is_rotational(str(f), _sys=sysroot) is want


def test_cli_single_file_helpers(tmp_path):
    from airdiffusion import cli

    assert cli._files(["transformer_2=/x/low.safetensors", " text_encoder = te.safetensors "]) == {
        "transformer_2": "/x/low.safetensors",
        "text_encoder": "te.safetensors",
    }
    with pytest.raises(ValueError, match="COMPONENT=PATH"):
        cli._files(["oops"])
    p = str(tmp_path / "qwen_image_edit_2509_bf16.safetensors")
    write_safetensors(p, {
        "model.diffusion_model.transformer_blocks.0.img_mod.1.weight": ("BF16", (2, 2), np.zeros(4, np.uint16).tobytes()),
        "model.diffusion_model.txt_norm.weight": ("BF16", (2,), np.zeros(2, np.uint16).tobytes()),
    })
    a = types.SimpleNamespace(model=p, base=None, component=None, file=None)
    repo, single, files, comp = cli._single_file_target(a)
    assert repo == "Qwen/Qwen-Image-Edit-2509" and single == os.path.abspath(p) and files == {} and comp is None
    a.base = "my/base"
    assert cli._single_file_target(a)[0] == "my/base"
    a = types.SimpleNamespace(model="Qwen/Qwen-Image", base=None, component=None, file=None)
    assert cli._single_file_target(a)[:2] == ("Qwen/Qwen-Image", None)


def test_plan_report_for_a_single_file(tmp_path):
    from airdiffusion.inspect_plan import plan_report

    p = str(tmp_path / "qwen_image_bf16.safetensors")
    tensors = {}
    for b in range(4):
        tensors[f"transformer_blocks.{b}.img_mlp.net.0.proj.weight"] = ("BF16", (2048, 2048), b"\0" * (2048 * 2048 * 2))
    tensors["txt_norm.weight"] = ("BF16", (8,), b"\0" * 16)
    tensors["transformer_blocks.0.img_mod.1.weight"] = ("BF16", (4, 4), b"\0" * 32)
    write_safetensors(p, tensors)
    out = plan_report(p, vram_gb=4, ram_gb=8, base=str(tmp_path / "no-such-base"))
    assert "transformer <- qwen_image_bf16.safetensors" in out and "4 blocks" in out


def test_repo_ids_use_a_copy_in_the_models_folder(tmp_path, monkeypatch):
    models = tmp_path / "models"
    (models / "Qwen-Image-2.1-Turbo" / "transformer").mkdir(parents=True)
    (models / "Qwen-Image-2.1-Turbo" / "model_index.json").write_text(json.dumps(INDEX))
    (models / "Incomplete").mkdir()
    monkeypatch.setenv("AIRDIFFUSION_MODELS", str(models))
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # any download attempt would fail
    want = str(models / "Qwen-Image-2.1-Turbo")
    assert hub.local_copy("Qwen/Qwen-Image-2.1-Turbo") == want
    assert hub.resolve_model_path("Qwen/Qwen-Image-2.1-Turbo") == want
    assert hub.resolve_model_path("Qwen/Qwen-Image-2.1-Turbo", subfolder="transformer") == want
    assert hub.read_model_index("Qwen/Qwen-Image-2.1-Turbo")["_class_name"] == "QwenImagePipeline"
    assert hub.local_copy("Qwen/Incomplete") is None and hub.local_copy("../x") is None and hub.local_copy("a/..") is None
    assert hub.models_dirs()[-1].endswith("models")


def test_local_models_list(tmp_path, monkeypatch):
    from airdiffusion import hub

    models = tmp_path / "models"
    (models / "Qwen-Image-2.1-Turbo" / "transformer").mkdir(parents=True)
    (models / "Qwen-Image-2.1-Turbo" / "model_index.json").write_text("{}")
    (models / "Qwen-Image-2.1-Turbo" / "transformer" / "a.safetensors").write_bytes(b"x" * 100)
    (models / "half-downloaded").mkdir()  # no model_index.json: not offered
    (models / "my_finetune.safetensors").write_bytes(b"y" * 10)
    (models / "diffusion_models").mkdir()
    (models / "diffusion_models" / "qwen_image_2512_bf16.safetensors").write_bytes(b"z" * 20)
    (models / "vae").mkdir()
    (models / "vae" / "ae.safetensors").write_bytes(b"v")  # not a whole model: not offered
    (models / ".hidden.safetensors").write_bytes(b"h")
    (models / "readme.txt").write_text("x")
    monkeypatch.setenv("AIRDIFFUSION_MODELS", str(models))
    found = {m["name"]: m for m in hub.list_local_models()}
    assert set(found) == {"Qwen-Image-2.1-Turbo", "my_finetune.safetensors", "qwen_image_2512_bf16.safetensors"}
    assert found["Qwen-Image-2.1-Turbo"]["kind"] == "folder" and found["Qwen-Image-2.1-Turbo"]["bytes"] == 100
    assert found["my_finetune.safetensors"]["kind"] == "file" and found["my_finetune.safetensors"]["bytes"] == 10
    assert os.path.isabs(found["qwen_image_2512_bf16.safetensors"]["path"])
    assert hub.list_local_models(limit=1) and len(hub.list_local_models(limit=1)) == 1


def test_models_dirs_are_unique_and_absolute(tmp_path, monkeypatch):
    from airdiffusion import hub

    monkeypatch.setenv("AIRDIFFUSION_MODELS", os.pathsep.join([str(tmp_path), str(tmp_path), " "]))
    dirs = hub.models_dirs()
    assert dirs[0] == str(tmp_path) and len(dirs) == len({os.path.normcase(d) for d in dirs})
    assert all(os.path.isabs(d) for d in dirs)


def test_in_hf_cache(tmp_path, monkeypatch):
    from airdiffusion import hub, utils

    monkeypatch.setattr(utils, "hf_cache_dir", lambda: str(tmp_path))
    snap = tmp_path / "models--Qwen--Qwen-Image" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    assert not hub.in_hf_cache("Qwen/Qwen-Image")
    (snap / "model_index.json").write_text("{}")
    assert hub.in_hf_cache("Qwen/Qwen-Image")
    assert not hub.in_hf_cache("Qwen/Other") and not hub.in_hf_cache("../x") and not hub.in_hf_cache(None)
