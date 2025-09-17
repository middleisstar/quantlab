# src/quantlab/strategies/allocation_plan.py
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd

from .base import Strategy
from ..core.registry import register_strategy

@dataclass
class Lot:
    ticker: str
    buy_date: str
    sell_date: str | None
    weight: float
    note: str | None = None

@register_strategy("allocation_plan")
class AllocationPlanStrategy(Strategy):
    """
    cfg_all['manual_allocation']['lots'] 에 담긴 LOTS를 읽어
    buy_date~sell_date 동안 weight를 더해 타겟 비중 타임라인을 생성합니다.
    """
    def __init__(self, cfg_all=None, **_):
        self.plan_cfg = (cfg_all or {}).get("manual_allocation", {})

    def build_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        lots_cfg = list(self.plan_cfg.get("lots", []))
        idx = prices.index
        all_tickers = prices.loc["close"].columns
        W = pd.DataFrame(0.0, index=idx, columns=all_tickers)

        lots = [Lot(**lot) for lot in lots_cfg]
        for l in lots:
            s = pd.Timestamp(l.buy_date)
            e = pd.Timestamp(l.sell_date) if l.sell_date else idx[-1]
            sel = idx[(idx >= s) & (idx <= e)]
            if l.ticker in W.columns and len(sel) > 0:
                W.loc[sel, l.ticker] += float(l.weight)

        # 비중 합이 1을 넘을 수 있음(의도적일 수 있음). 필요시 정규화는 YAML에서 별도 옵션으로.
        return W.fillna(0.0)
