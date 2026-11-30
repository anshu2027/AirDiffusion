import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
ROOT = os.path.dirname(TESTS)
for p in (os.path.join(TESTS, "faketorch"), ROOT, TESTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_fake_cuda():
    import torch

    torch.cuda._configure(available=True, capacity=8 << 30, register_ok=True, oom_after=None, bf16=True)
    torch.set_default_dtype(torch.float32)
    yield
    torch.cuda._configure(oom_after=None)
