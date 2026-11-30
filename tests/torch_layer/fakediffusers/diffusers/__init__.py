"""A tiny stand-in for diffusers, only for the single-file pipeline test (tests/torch_layer).

It has what airdiffusion touches: ModelMixin with load_config/from_config, a pipeline class with
from_pretrained(path, **components), and the single-file conversion tables.
"""

from __future__ import annotations

import json
import os

import torch.nn as nn

__version__ = "0.99.0+fake"


class ConfigMixin:
    config_name = "config.json"

    @classmethod
    def load_config(cls, path, **kwargs):
        with open(os.path.join(path, cls.config_name), encoding="utf-8") as f:
            return json.load(f)

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(**{k: v for k, v in dict(config).items() if not k.startswith("_")})


class ModelMixin(nn.Module, ConfigMixin):
    _keep_in_fp32_modules = None


from sf_models import QModel  # noqa: E402


class QModelTransformer(QModel, ModelMixin):
    pass


class OtherTransformer(QModel, ModelMixin):
    """Same weights, but diffusers has no single-file converter for it."""


class FakeScheduler:
    def __init__(self, cfg):
        self.cfg = cfg


class FakePipeline:
    def __init__(self, transformer, scheduler, transformer_2=None):
        self.transformer = transformer
        self.transformer_2 = transformer_2
        self.scheduler = scheduler

    @property
    def components(self):
        return {"transformer": self.transformer, "transformer_2": self.transformer_2, "scheduler": self.scheduler}

    @classmethod
    def from_pretrained(cls, path, torch_dtype=None, transformer=None, transformer_2=None, use_safetensors=True, **kwargs):
        if transformer is None:
            raise AssertionError("the test expects the streamed transformer to be passed in")
        with open(os.path.join(path, "scheduler", "scheduler_config.json"), encoding="utf-8") as f:
            sched = FakeScheduler(json.load(f))
        return cls(transformer, sched, transformer_2)

    def __call__(self, x, t):
        y = self.transformer(x, t)
        if self.transformer_2 is not None:
            y = self.transformer_2(y, t)
        return y
