# src/quantlab/core/metrics.py
import pandas as pd
import numpy as np
from .registry import register_metric

class MetricBase:
    name = "base"
    def series(self, result: dict) -> pd.Series:
        raise NotImplementedError

@register_metric("daily_return")
class DailyReturn(MetricBase):
    name = "daily_return"
    def series(self, result: dict) -> pd.Series:
        eq = result["equity"]["equity"].astype(float)
        return eq.pct_change().fillna(0.0)

@register_metric("cum_return")
class CumReturn(MetricBase):
    name = "cum_return"
    def series(self, result: dict) -> pd.Series:
        r = DailyReturn().series(result)
        return (1.0 + r).cumprod() - 1.0

@register_metric("drawdown")
class Drawdown(MetricBase):
    name = "drawdown"
    def series(self, result: dict) -> pd.Series:
        eq = result["equity"]["equity"].astype(float)
        peak = eq.cummax()
        dd = eq / peak - 1.0
        return dd.fillna(0.0)

@register_metric("rolling_sharpe_63")
class RollingSharpe63(MetricBase):
    name = "rolling_sharpe_63"
    def series(self, result: dict) -> pd.Series:
        r = DailyReturn().series(result)
        ex = r  # rf≈0 가정
        mu = ex.rolling(63).mean()
        sd = ex.rolling(63).std(ddof=0)
        sharpe = mu / sd.replace(0.0, np.nan)
        return sharpe.replace([np.inf, -np.inf], np.nan)
