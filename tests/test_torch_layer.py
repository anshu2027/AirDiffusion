"""Runs tests/torch_layer/ in a subprocess on the numpy-backed fake torch (tests/faketorch).

The fake shadows any real PyTorch only inside that subprocess. On a machine with real PyTorch and a
GPU, `python -m airdiffusion selftest` additionally checks the same paths on the real thing.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def test_torch_layer_on_fake_torch():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "faketorch"), ROOT, HERE] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", os.path.join(HERE, "torch_layer")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if r.returncode != 0:
        raise AssertionError("torch-layer tests failed:\n" + r.stdout[-12000:] + r.stderr[-4000:])
