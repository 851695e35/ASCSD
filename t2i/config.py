"""Resolve a backbone and objective into one training recipe."""

from pathlib import Path
from types import SimpleNamespace

import yaml

DEFAULT = Path(__file__).with_name("config.yaml")


def resolve(backbone, method, path=DEFAULT, **overrides):
    path = Path(path)
    recipes = yaml.safe_load(path.read_text(encoding="utf-8"))
    methods = list(recipes["methods"])
    if path != DEFAULT:
        # A custom YAML file can change settings but cannot add an objective.
        supported = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))["methods"]
        methods = [name for name in methods if name in supported]
    if backbone not in recipes["backbones"] or method not in methods:
        raise ValueError(
            f"Unknown recipe {backbone}/{method}. "
            f"Choose from {list(recipes['backbones'])} and {methods}"
        )
    model = recipes["backbones"][backbone].copy()
    specific = model.pop("overrides", {}).get(method, {})
    params = recipes["defaults"] | model | recipes["methods"][method] | specific
    for key, value in overrides.items():
        if key not in params:
            raise ValueError(f"Unknown setting {key}")
        if value is not None:
            params[key] = value
    cfg = SimpleNamespace(backbone=backbone, method=method, **params)
    for key in ("batch", "steps", "ttur", "sampling_steps", "size", "max_prompts"):
        value = getattr(cfg, key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg.w_dm and (cfg.fake_lr is None or cfg.fake_lr <= 0):
        raise ValueError("DM needs a positive fake learning rate")
    if not cfg.w_dm and (cfg.ttur != 1 or cfg.ida is not None):
        raise ValueError("TTUR and IDA require DM")
    if cfg.size % 16:
        raise ValueError("Image size must be divisible by 16")
    return cfg
