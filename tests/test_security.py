"""Hostile or broken model files must fail cleanly - never read outside the model folder."""

import json
import os
import struct

import pytest

from airdiffusion.st_index import SafetensorsError, find_weight_files, index_file, write_safetensors


def _raw(path, header: dict, data: bytes = b""):
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + data)


@pytest.mark.parametrize(
    "bad",
    ["../../etc/passwd.safetensors", "/abs/x.safetensors", "sub/x.safetensors", "..\\x.safetensors", "C:x.safetensors", "x.bin", ".hidden.safetensors", 5],
)
def test_index_json_cannot_escape_the_folder(tmp_path, bad):
    write_safetensors(str(tmp_path / "ok.safetensors"), {"a": ("F32", (1,), b"\0" * 4)})
    with open(tmp_path / "model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": {"a": "ok.safetensors", "b": bad}}, f)
    with pytest.raises(SafetensorsError):
        find_weight_files(str(tmp_path))


@pytest.mark.parametrize(
    "entry",
    [
        {"dtype": "F32", "shape": [2], "data_offsets": [8, 0]},  # end < begin
        {"dtype": "F32", "shape": [-2], "data_offsets": [0, 8]},  # negative dim
        {"dtype": "F32", "shape": [2], "data_offsets": [-8, 0]},
        {"dtype": "F32", "shape": [2]},  # no offsets
        {"dtype": "F32", "shape": "xx", "data_offsets": [0, 8]},
        {"dtype": 7, "shape": [2], "data_offsets": [0, 8]},
        {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]},  # size mismatch
        {"dtype": "F32", "shape": [2], "data_offsets": [0, 8000]},  # past EOF
        {"dtype": "Q4_K", "shape": [2], "data_offsets": [0, 8]},  # quantized: unsupported
        "garbage",
    ],
)
def test_malformed_headers_are_rejected(tmp_path, entry):
    p = str(tmp_path / "m.safetensors")
    _raw(p, {"t": entry}, b"\0" * 8)
    with pytest.raises(SafetensorsError):
        index_file(p)


def test_huge_header_length_is_rejected(tmp_path):
    p = str(tmp_path / "m.safetensors")
    with open(p, "wb") as f:
        f.write(struct.pack("<Q", 1 << 40) + b"{}")
    with pytest.raises(SafetensorsError):
        index_file(p)


def test_telemetry_is_off():
    import airdiffusion.utils  # noqa: F401

    assert os.environ.get("HF_HUB_DISABLE_TELEMETRY") == "1"
