# src/quantlab/strategies/external_signal.py
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

from .base import Strategy
from ..core.registry import register_strategy
from ..core.rebal import month_end_dates, week_end_dates, normalize_rows

def _read_signal(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"signal file not found: {p}")
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p, parse_dates=["date"])
    else:
        df = pd.read_parquet(p)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
    return df

def _rebal_days(idx: pd.DatetimeIndex, rebal: str) -> pd.DatetimeIndex:
    if rebal == "week_end":
        return week_end_dates(idx)
    # default: month_end
    return month_end_dates(idx)

@register_strategy("external_signal_weights")
class ExternalSignalWeights(Strategy):
    """
    format='score'  : 리밸런싱 시점마다 점수 상위 top_n 균등(정규화)
    format='weight' : 입력 weight를 그대로 사용(ffill, 필요시 정규화)
    """
    def __init__(self,
                 signal_path: str,
                 format: str = "score",          # "score" | "weight"
                 rebal: str = "month_end",       # "month_end" | "week_end"
                 top_n: int = 20,
                 normalize: bool = True,
                 **_):
        self.signal_path = signal_path
        self.format = format
        self.rebal = rebal
        self.top_n = int(top_n)
        self.normalize = bool(normalize)

    def build_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        idx = prices.index
        cols = prices.loc["close"].columns
        sdf = _read_signal(self.signal_path)

        # 포맷 정규화
        if self.format == "score":
            if not {"date", "ticker", "score"}.issubset(set(sdf.columns)):
                raise ValueError("score format requires columns: date,ticker,score")
            pivot = sdf.pivot_table(index="date", columns="ticker", values="score")
        elif self.format == "weight":
            if not {"date", "ticker", "weight"}.issubset(set(sdf.columns)):
                raise ValueError("weight format requires columns: date,ticker,weight")
            pivot = sdf.pivot_table(index="date", columns="ticker", values="weight")
        else:
            raise ValueError("format must be 'score' or 'weight'")

        pivot.index = pd.to_datetime(pivot.index)
        pivot = pivot.reindex(columns=cols)

        if self.format == "score":
            rbd = _rebal_days(idx, self.rebal)
            snap = pivot.reindex(rbd).dropna(how="all")
            ranks = snap.rank(axis=1, ascending=False, method="first")
            sel = (ranks <= self.top_n).astype(float)
            W_rbd = normalize_rows(sel) if self.normalize else sel
            W = W_rbd.reindex(idx).ffill().fillna(0.0)
        else:
            # weight 모드: 그대로 사용 (결측 ffill)
            W = pivot.reindex(idx).ffill().fillna(0.0)
            if self.normalize:
                W = normalize_rows(W)

        return W.reindex(columns=cols).fillna(0.0)
