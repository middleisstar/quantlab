# src/quantlab/strategies/xs_momentum.py
from __future__ import annotations
import pandas as pd
import numpy as np

from .base import Strategy
from ..core.registry import register_strategy
from ..core.rebal import month_end_dates, normalize_rows

def _get_close_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    cols = prices.columns
    if isinstance(cols, pd.MultiIndex):
        for lvl in range(cols.nlevels):
            if any(lbl == "close" for lbl in cols.get_level_values(lvl).unique()):
                return prices.xs("close", level=lvl, axis=1)
    raise KeyError("Cannot find 'close' in prices.columns")

@register_strategy("xs_momentum_topn")
class XSMomentumTopN(Strategy):
    """lookback 기간 수익률로 월말마다 상위 N개 균등 비중"""
    def __init__(self, lookback_days: int = 126, top_n: int = 10, min_price: float | None = None, **_):
        self.lb = int(lookback_days)
        self.top_n = int(top_n)
        self.min_price = min_price

    def build_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        close = _get_close_from_prices(prices).copy()

        # 자격 필터(선택): 최소 주가 이상만
        if self.min_price is not None:
            eligible = (close >= float(self.min_price)).astype(float)
        else:
            eligible = close.notna().astype(float)

        # lookback 수익률
        mom = close.pct_change(self.lb)

        # 리밸런싱 시점: 월말
        rbd = month_end_dates(close.index)

        # 스냅샷에서 랭킹
        mom_rbd = mom.reindex(rbd)
        eligible_rbd = eligible.reindex(rbd).fillna(0.0)

        ranks = mom_rbd.rank(axis=1, ascending=False, method="first")
        sel = (ranks <= self.top_n).astype(float) * eligible_rbd

        # 균등 비중 → 일별 ffill
        W_rbd = normalize_rows(sel)
        W = W_rbd.reindex(close.index).ffill().fillna(0.0)

        return W.reindex(columns=close.columns).fillna(0.0)
