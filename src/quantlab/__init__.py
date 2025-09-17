# src/quantlab/__init__.py

"""
QuantLab: A modular backtesting framework for investment strategies.
"""

__version__ = "0.1.0"

# core 모듈에서 필요한 인터페이스/헬퍼 공개
from .core.config import load_config
from .core.engine import PortfolioEngine
from .core.execution import ExecutionConfig
from .core.registry import get_strategy, get_provider, get_metric

# strategies / data / reporting 모듈을 import하여
# 내부의 @register_* 데코레이터가 실행되도록 한다.
from . import strategies  # noqa: F401
from . import data        # noqa: F401
from . import reporting   # noqa: F401

# 외부 사용자한테 공개할 이름들
__all__ = [
    "load_config",
    "PortfolioEngine",
    "ExecutionConfig",
    "get_strategy",
    "get_provider",
    "get_metric",
    "strategies",
    "data",
    "reporting",
]
