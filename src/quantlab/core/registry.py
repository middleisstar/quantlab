# src/quantlab/core/registry.py
from typing import Dict, Type, Any

_STRATEGIES: Dict[str, Type] = {}
_METRICS: Dict[str, Type] = {}
_PROVIDERS: Dict[str, Type] = {}

def register_strategy(name: str):
    def deco(cls: Type):
        _STRATEGIES[name] = cls
        return cls
    return deco

def register_metric(name: str):
    def deco(cls: Type):
        _METRICS[name] = cls
        return cls
    return deco

def register_provider(name: str):
    def deco(cls: Type):
        _PROVIDERS[name] = cls
        return cls
    return deco

def get_strategy(name: str) -> Type:
    if name not in _STRATEGIES:
        raise KeyError(f"Strategy '{name}' not registered. Registered: {list(_STRATEGIES)}")
    return _STRATEGIES[name]

def get_metric(name: str) -> Type:
    if name not in _METRICS:
        raise KeyError(f"Metric '{name}' not registered. Registered: {list(_METRICS)}")
    return _METRICS[name]

def get_provider(name: str) -> Type:
    if name not in _PROVIDERS:
        raise KeyError(f"Provider '{name}' not registered. Registered: {list(_PROVIDERS)}")
    return _PROVIDERS[name]
