import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

# these run in a subprocess on the fake torch (see test_torch_layer.py)
collect_ignore = ["torch_layer", "faketorch"]
