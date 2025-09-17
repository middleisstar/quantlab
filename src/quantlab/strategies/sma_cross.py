# src/quantlab/strategies/sma_cross.py
from __future__ import annotations
import pandas as pd

from .base import Strategy
from ..core.registry import register_strategy
from ..core.rebal import normalize_rows

def _get_close_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    cols = prices.columns
    if isinstance(cols, pd.MultiIndex):
        for lvl in range(cols.nlevels):
            if any(lbl == "close" for lbl in cols.get_level_values(lvl).unique()):
                return prices.xs("close", level=lvl, axis=1)
    raise KeyError("Cannot find 'close' in prices.columns")

@register_strategy("sma_cross_eqw")
class SMACrossEqualWeight(Strategy):
    """각 종목의 SMA(fast) > SMA(slow)면 1, 아니면 0 → 보유 종목 균등 비중"""
    def __init__(self, fast: int = 20, slow: int = 60, **_):
        assert fast > 0 and slow > 0 and fast < slow, "fast<slow 여야 합니다"
        self.fast, self.slow = int(fast), int(slow)

    def build_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        close = _get_close_from_prices(prices)
        ma_f = close.rolling(self.fast).mean()
        ma_s = close.rolling(self.slow).mean()
        long_sig = (ma_f > ma_s).astype(float)

        W = normalize_rows(long_sig)
        return W.reindex(columns=close.columns).fillna(0.0)
