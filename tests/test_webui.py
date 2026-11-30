"""The local web UI's HTTP layer: authentication, CSRF/DNS-rebinding defences, file serving."""

import http.client
import json
import os
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from airdiffusion.webui import App, _handler


@pytest.fixture()
def server(tmp_path):
    app = App(str(tmp_path / "out"))
    with open(os.path.join(app.out_dir, "a.png"), "wb") as f:
        f.write(b"\x89PNG fake")
    token = "tok-123"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = httpd.server_address[1]
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    httpd.RequestHandlerClass = _handler(app, token, hosts)
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    yield port, token, app
    httpd.shutdown()
    httpd.server_close()
    app.close()


def req(port, method, path, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    h = {"Host": host or f"127.0.0.1:{port}"}
    h.update(headers or {})
    data = json.dumps(body).encode() if body is not None else None
    if data is not None:
        h["Content-Type"] = "application/json"
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    out = (r.status, dict(r.getheaders()), r.read())
    c.close()
    return out


def test_needs_the_token(server):
    port, token, _ = server
    assert req(port, "GET", "/")[0] == 403
    assert req(port, "GET", "/api/state")[0] == 403
    assert req(port, "GET", "/?token=wrong")[0] == 403
    st, hd, _ = req(port, "GET", f"/?token={token}")
    assert st == 303 and "adt=" + token in hd["Set-Cookie"] and "HttpOnly" in hd["Set-Cookie"]
    st, hd, body = req(port, "GET", "/", headers={"Cookie": f"adt={token}"})
    assert st == 200 and b"<html" in body and "frame-ancestors 'none'" in hd["Content-Security-Policy"]
    st, _, body = req(port, "GET", "/api/state", headers={"Cookie": f"adt={token}"})
    assert st == 200 and json.loads(body)["task"] is None


def test_posts_need_header_token_and_same_origin(server):
    port, token, app = server
    assert req(port, "POST", "/api/stop", {}, headers={"Cookie": f"adt={token}"})[0] == 403  # cookie alone: no
    assert req(port, "POST", "/api/stop", {}, headers={"X-Token": token, "Origin": "http://evil.example"})[0] == 403
    st, _, body = req(port, "POST", "/api/stop", {}, headers={"X-Token": token, "Origin": f"http://127.0.0.1:{port}"})
    assert st == 200 and app.stop
    st, _, body = req(port, "POST", "/api/generate", {"prompt": "x"}, headers={"X-Token": token})
    assert st == 409 and "load a model" in json.loads(body)["error"]


def test_dns_rebinding_host_is_rejected(server):
    port, token, _ = server
    assert req(port, "GET", f"/?token={token}", host="attacker.example:80")[0] == 403
    assert req(port, "POST", "/api/stop", {}, headers={"X-Token": token}, host="attacker.example")[0] == 403


def test_outputs_cannot_escape(server):
    port, token, _ = server
    ck = {"Cookie": f"adt={token}"}
    st, hd, body = req(port, "GET", "/outputs/a.png", headers=ck)
    assert st == 200 and hd["Content-Type"] == "image/png"
    for bad in ("/outputs/../secret.png", "/outputs/..%2Fsecret.png", "/outputs/%2e%2e%2fx.png", "/outputs/x.txt", "/outputs/sub/a.png", "/outputs/.a.png"):
        assert req(port, "GET", bad, headers=ck)[0] == 404, bad


def test_oversized_and_malformed_bodies(server):
    port, token, _ = server
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.putrequest("POST", "/api/load")
    c.putheader("Host", f"127.0.0.1:{port}")
    c.putheader("X-Token", token)
    c.putheader("Content-Length", str(1 << 30))
    c.endheaders()
    assert c.getresponse().status == 413
    c.close()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("POST", "/api/load", body=b"[1,2", headers={"Host": f"127.0.0.1:{port}", "X-Token": token})
    assert c.getresponse().status == 400
    c.close()


def test_upload_box_follows_the_loaded_pipeline(tmp_path):
    from airdiffusion.webui import App

    class Pipe:
        def __init__(self, params):
            self.params = params

        def call_signature(self):
            return self.params

    app = App(str(tmp_path / "out"))
    try:
        assert app.state()["takes_images"] is False  # nothing loaded
        app.pipe = Pipe(["prompt", "image", "height"])  # Qwen-Image 2.1: generation + optional editing
        assert app.state()["takes_images"] is True
        app.pipe = Pipe(["prompt", "height"])  # text-to-image only
        assert app.state()["takes_images"] is False
    finally:
        app.pipe = None
        app.close()


# ---------------------------------------------------------------------------------------------
# 0.4.0 page and backend
# ---------------------------------------------------------------------------------------------
import base64  # noqa: E402
import io  # noqa: E402
import re  # noqa: E402

from airdiffusion import webui  # noqa: E402


class FakePipe:
    """What App needs from an AirPipeline: the call signature and the wrapped diffusers pipeline."""

    def __init__(self, params, cls="QwenImage21Pipeline", vsf=16, model_id="Qwen/Qwen-Image-2.1"):
        self.params = params
        self.pipe = type(cls, (), {"vae_scale_factor": vsf})()
        self.model_id = self.source = model_id
        self.closed = False

    def call_signature(self):
        return self.params

    def close(self):
        self.closed = True

    def plan(self):
        return "transformer: 60 blocks streamed"


QWEN21 = ["prompt", "negative_prompt", "image", "width", "height", "num_inference_steps", "true_cfg_scale", "guidance_scale", "callback_on_step_end"]
TEXT_ONLY = ["prompt", "negative_prompt", "width", "height", "num_inference_steps", "guidance_scale"]


def png_data_url(size=(64, 48), mode="RGB"):
    from PIL import Image

    buf = io.BytesIO()
    Image.new(mode, size, (10, 200, 30) if mode == "RGB" else (10, 200, 30, 128)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.fixture()
def app(tmp_path):
    a = App(str(tmp_path / "out"))
    started = []
    a._start = lambda task, fn: started.append((task, fn))  # validate only: nothing runs in the background
    a.started = started
    yield a
    a.pipe = None
    a.close()


def loaded(app, params=QWEN21, model_id="Qwen/Qwen-Image-2.1", **kw):
    app.pipe = FakePipe(params, model_id=model_id, **kw)
    app.model_id = app.source = model_id
    return app


def test_page_is_self_contained_and_escapes_nothing_from_the_server():
    page = webui.page_html()
    assert "__TOKEN__" in page and page.count("__TOKEN__") == 1
    # nothing is loaded from the internet: the only URL is the SVG namespace
    urls = set(re.findall(r"https?://[^\s\"'`)]+", page))
    assert urls <= {"http://www.w3.org/2000/svg"}, urls
    assert "innerHTML" not in page and "insertAdjacentHTML" not in page and "eval(" not in page
    for needed in ('id="ref-file"', "multiple", 'id="refs"', "paste", "drop", 'id="strip"', 'id="open-outputs"'):
        assert needed in page


def test_page_file_missing_gives_a_clear_message(monkeypatch, tmp_path):
    monkeypatch.setattr(webui, "PAGE_FILE", str(tmp_path / "missing.html"))
    assert "Reinstall airdiffusion" in webui.page_html()


def test_state_describes_presets_caps_and_limits(app):
    s = app.state()
    assert s["version"] and s["caps"] is None and s["takes_images"] is False and s["job"] is None
    p = s["presets"]["Qwen/Qwen-Image-2.1"]
    assert p["license"].startswith("Qwen Research License") and p["url"] == "https://huggingface.co/Qwen/Qwen-Image-2.1"
    assert p["images"] == {"min": 0, "best": 10, "max": 10} and p["gated"] is False
    assert s["presets"]["black-forest-labs/FLUX.1-dev"]["gated"] is True
    assert s["limits"]["refs"] == webui.MAX_REFS and isinstance(s["local_models"], list)
    loaded(app)
    caps = app.state()["caps"]
    assert caps["images"] == {"min": 0, "best": 10, "max": 10} and caps["size_multiple"] == 32
    assert caps["negative"] and caps["true_cfg"] and caps["guidance"]
    loaded(app, TEXT_ONLY, model_id="Tongyi-MAI/Z-Image-Turbo", cls="ZImagePipeline", vsf=8)
    caps = app.state()["caps"]
    assert caps["images"] is None and caps["size_multiple"] == 16 and not caps["true_cfg"]
    loaded(app, QWEN21, model_id="Qwen/Qwen-Image-Edit", cls="QwenImageEditPipeline", vsf=8)
    assert app.state()["caps"]["images"] == {"min": 1, "best": 1, "max": 1}
    json.dumps(app.state())  # everything is JSON


def test_generate_validates_before_starting(app):
    assert app.generate({"prompt": "x"}) == "load a model first"
    loaded(app)
    assert app.generate({"prompt": "   "}) == "write a prompt first"
    assert app.generate({"prompt": 5}) == "write a prompt first"
    for req, msg in [
        ({"steps": "abc"}, "steps must be a number"),
        ({"steps": "2.5"}, "steps must be a whole number"),
        ({"steps": 0}, "steps must be between 1 and 500"),
        ({"width": 100}, "width must be between 256 and 4096"),
        ({"height": 99999}, "height must be between 256 and 4096"),
        ({"count": 17}, "number of images must be between 1 and 16"),
        ({"seed": -1}, "seed must be between 0"),
        ({"seed": True}, "seed must be a number"),
        ({"guidance": "nan"}, "guidance must be a number"),
        ({"true_cfg": "inf"}, "true CFG scale must be a number"),
        ({"images": "x"}, "images must be a list"),
        ({"images": [png_data_url()] * (webui.MAX_REFS + 1)}, f"use at most {webui.MAX_REFS} reference images"),
        ({"images": ["data:image/png;base64,AAAA"]}, "reference image 1 could not be used"),
        ({"images": ["data:text/plain,hello"]}, "reference image 1 could not be used: it is not base64 data"),
    ]:
        assert msg in (app.generate(dict({"prompt": "a cat"}, **req)) or ""), (req, msg)
    assert not app.started
    assert app.generate({"prompt": "a cat", "steps": "8", "width": "1024", "height": 768, "seed": "", "images": [png_data_url()]}) is None
    assert app.started and app.started[0][0] == "generating"


def test_reference_rules_follow_the_model(app):
    loaded(app, TEXT_ONLY, model_id="Tongyi-MAI/Z-Image-Turbo", cls="ZImagePipeline", vsf=8)
    assert "does not use reference images" in app.generate({"prompt": "x", "images": [png_data_url()]})
    loaded(app, QWEN21, model_id="Qwen/Qwen-Image-Edit-2511", cls="QwenImageEditPlusPipeline", vsf=8)
    assert "add a reference image" in app.generate({"prompt": "x"})
    loaded(app, QWEN21, model_id="Qwen/Qwen-Image-Edit", cls="QwenImageEditPipeline", vsf=8)
    assert "uses at most 1 reference image - remove 1" in app.generate({"prompt": "x", "images": [png_data_url()] * 2})
    assert not app.started


def test_reference_images_are_decoded_safely(app, monkeypatch):
    from PIL import Image

    loaded(app)
    rgba = app._decode_image(png_data_url(mode="RGBA"))
    assert rgba.mode == "RGBA"  # Qwen-Image-2.1 keeps transparency
    loaded(app, QWEN21, model_id="Qwen/Qwen-Image-Edit-2511", cls="QwenImageEditPlusPipeline", vsf=8)
    assert app._decode_image(png_data_url(mode="RGBA")).mode == "RGB"
    # EXIF rotation (phone photos) is applied
    img = Image.new("RGB", (40, 20), (1, 2, 3))
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    out = app._decode_image("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
    assert out.size == (20, 40)
    # decompression bombs are refused before decoding
    monkeypatch.setattr(webui, "MAX_PIXELS", 100)
    with pytest.raises(ValueError, match="too large"):
        app._decode_image(png_data_url(size=(20, 20)))


def test_load_validates_its_options(app, tmp_path):
    assert "enter a model" in app.load("  ")
    assert "unknown precision" in app.load("Qwen/Qwen-Image", dtype="int4")
    assert "VRAM kept free (GB) must be a number" in app.load("Qwen/Qwen-Image", memory={"vram_reserve_gb": "lots"})
    assert "RAM limit (GB) must be between 0 and 4096" in app.load("Qwen/Qwen-Image", memory={"ram_budget_gb": -1})
    assert "only used with a single .safetensors file" in app.load("Qwen/Qwen-Image", base="Qwen/Qwen-Image")
    assert not app.started
    assert app.load('"Qwen/Qwen-Image"', dtype="BF16", memory={"vram_reserve_gb": "1.5", "ram_budget_gb": ""}) is None
    assert app.started[0][0] == "loading"


def test_load_passes_memory_options_to_the_pipeline(tmp_path, monkeypatch):
    import sys
    import types

    seen = {}

    class AirPipeline:
        @classmethod
        def from_pretrained(cls, model, **kw):
            seen.update(kw, model=model)
            return FakePipe(QWEN21)

    monkeypatch.setitem(sys.modules, "airdiffusion.pipeline", types.SimpleNamespace(AirPipeline=AirPipeline))
    app = App(str(tmp_path / "out"))
    try:
        assert app.load("Qwen/Qwen-Image-2.1", "fp16", "", {"vram_reserve_gb": "2", "ram_reserve_gb": 6}) is None
        for _ in range(100):
            if app.task is None:
                break
            time.sleep(0.02)
        assert app.error is None and app.pipe is not None
        assert seen == {"model": "Qwen/Qwen-Image-2.1", "dtype": "fp16", "base": None, "vram_reserve_gb": 2.0, "ram_reserve_gb": 6.0}
    finally:
        app.pipe = None
        app.close()


def test_stop_and_job_progress(app):
    app.task = "generating"
    now = time.time()
    app.job = {"image": 0, "count": 2, "step": 3, "steps": 10, "t0": now - 30, "t_img": now - 30, "t_ref": now - 28, "k_ref": 1, "sps": 2.0, "done": []}
    view = app.state()["job"]
    assert view["image"] == 1 and view["count"] == 2 and view["step"] == 3 and 29 <= view["elapsed"] <= 31
    assert view["eta"] == pytest.approx(7 * 2.0 + 10 * 2.0, abs=0.2)
    app.request_stop()
    assert app.stop and app.state()["stopping"]
    app.task = None


def test_errors_get_a_hint(app):
    assert "GPU ran out of memory" in webui._friendly(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert "ran out of RAM" in webui._friendly(MemoryError())
    assert "disk is full" in webui._friendly(OSError(28, "No space left on device"))
    assert webui._friendly(ValueError("x")) == "ValueError: x"


def test_recent_outputs_keep_their_prompt_and_seed(tmp_path):
    from PIL import Image

    from airdiffusion.generate import png_metadata

    out = tmp_path / "out"
    out.mkdir()
    Image.new("RGB", (8, 8)).save(out / "20260101-000000_a-cat_5.png", pnginfo=png_metadata({"prompt": "a cat", "seed": 5, "seconds": 3.2}))
    Image.new("RGB", (8, 8)).save(out / "other.png")
    (out / "notes.txt").write_text("x")
    app = App(str(out))
    try:
        rec = {r["name"]: r for r in app.state()["recent"]}
        assert set(rec) == {"20260101-000000_a-cat_5.png", "other.png"}
        assert rec["20260101-000000_a-cat_5.png"]["prompt"] == "a cat" and rec["20260101-000000_a-cat_5.png"]["seed"] == 5
        assert rec["other.png"]["seed"] is None
    finally:
        app.close()


def test_thumbnails_and_caching(server):
    from PIL import Image

    port, token, app = server
    ck = {"Cookie": f"adt={token}"}
    Image.new("RGBA", (600, 300), (1, 2, 3, 100)).save(os.path.join(app.out_dir, "t.png"))
    st, hd, body = req(port, "GET", "/thumbs/t.png", headers=ck)
    assert st == 200 and hd["Content-Type"] == "image/png"
    assert Image.open(io.BytesIO(body)).size == (webui.THUMB_SIDE, webui.THUMB_SIDE // 2)
    st, hd2, _ = req(port, "GET", "/thumbs/t.png", headers=dict(ck, **{"If-None-Match": hd["ETag"]}))
    assert st == 304
    st, hd, _ = req(port, "GET", "/outputs/t.png", headers=ck)
    assert st == 200 and hd["ETag"] and "no-cache" in hd["Cache-Control"]
    assert req(port, "GET", "/outputs/t.png", headers=dict(ck, **{"If-None-Match": hd["ETag"]}))[0] == 304
    assert req(port, "GET", "/thumbs/a.png", headers=ck)[0] == 404  # not a real PNG: no preview, no crash
    for bad in ("/thumbs/../t.png", "/thumbs/x.mp4", "/thumbs/C:t.png", "/thumbs/t.png%00.png"):
        assert req(port, "GET", bad, headers=ck)[0] == 404, bad
    assert req(port, "GET", "/thumbs/t.png")[0] == 403  # still needs the session


def test_open_outputs_endpoint(server, monkeypatch):
    port, token, app = server
    calls = []
    monkeypatch.setattr(app, "open_outputs", lambda: calls.append(1))
    assert req(port, "POST", "/api/open-outputs", {}, headers={"Cookie": f"adt={token}"})[0] == 403
    st, _, body = req(port, "POST", "/api/open-outputs", {}, headers={"X-Token": token})
    assert st == 200 and calls == [1]


def test_load_endpoint_passes_memory(server, monkeypatch):
    port, token, app = server
    seen = []
    monkeypatch.setattr(app, "load", lambda *a: seen.append(a))
    req(port, "POST", "/api/load", {"model": "m", "dtype": "bf16", "base": "", "memory": {"vram_reserve_gb": "2"}}, headers={"X-Token": token})
    req(port, "POST", "/api/load", {"model": "m", "memory": "nonsense"}, headers={"X-Token": token})
    assert seen == [("m", "bf16", "", {"vram_reserve_gb": "2"}), ("m", "auto", "", {})]


def test_non_ascii_tokens_do_not_crash_the_server(server):
    port, token, _ = server
    st, _, _ = req(port, "POST", "/api/stop", {}, headers={"X-Token": "été".encode().decode("latin-1")})
    assert st == 403
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("POST", "/api/stop", body=b"{}", headers={"Host": f"127.0.0.1:{port}", "X-Token": token, "Content-Length": "abc"})
    assert c.getresponse().status == 400
    c.close()
