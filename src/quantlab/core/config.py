# src/quantlab/core/config.py
from pathlib import Path
from functools import reduce
from typing import Any, Dict
import yaml

def _deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out

def load_yaml(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def load_config(*paths: str) -> Dict[str, Any]:
    docs = [load_yaml(p) for p in paths if p]
    return reduce(_deep_merge, docs, {})
