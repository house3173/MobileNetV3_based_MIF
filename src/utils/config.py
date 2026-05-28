"""Configuration loader with YAML support, dotted overrides and dict access."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml


class ConfigNode(dict):
    """A dict that also supports attribute-style access (``cfg.train.epochs``)."""

    def __getattr__(self, item: str) -> Any:  # noqa: D401
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        return value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __deepcopy__(self, memo: dict) -> "ConfigNode":
        return ConfigNode(_to_node(copy.deepcopy(dict(self), memo)))


def _to_node(obj: Any) -> Any:
    """Recursively convert mappings to :class:`ConfigNode`."""
    if isinstance(obj, Mapping):
        return ConfigNode({k: _to_node(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_node(v) for v in obj]
    return obj


def load_config(path: str | Path) -> ConfigNode:
    """Load a YAML config file and return it as a :class:`ConfigNode`."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _to_node(raw)


def merge_overrides(cfg: ConfigNode, overrides: Iterable[str]) -> ConfigNode:
    """Apply ``key.path=value`` style overrides to a config.

    Values are parsed as YAML scalars, so ``lr=1e-4``, ``amp=true``,
    ``layers=[a,b]`` all work.
    """
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must be in key=value form.")
        key, raw_val = item.split("=", 1)
        value = yaml.safe_load(raw_val)
        _set_by_path(cfg, key.split("."), value)
    return cfg


def _set_by_path(node: ConfigNode, keys: list[str], value: Any) -> None:
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = ConfigNode()
        node = node[k]
    node[keys[-1]] = _to_node(value) if isinstance(value, (dict, list)) else value


def save_config(cfg: ConfigNode, path: str | Path) -> None:
    """Dump the config to a YAML file for reproducibility."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(_to_plain(cfg), f, sort_keys=False)


def _to_plain(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain(v) for v in obj]
    return obj
