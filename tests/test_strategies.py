# tests/test_strategies.py
import pandas as pd
import numpy as np

from quantlab.strategies.xs_momentum import XSMomentumTopN
from quantlab.strategies.sma_cross import SMACrossEqualWeight

def make_prices_month_ends():
    """
    월말 3개 날짜로 합성 종가 생성.
    Tickers: X, Y, Z
    모멘텀(lookback=1) 기준으로 2번째→3번째 구간의 수익률이
    X > Y > Z 가 되도록 세팅.
    """
    dates = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-29"])
    idx = pd.DatetimeIndex(dates)
    cols = ["X", "Y", "Z"]

    # 2월말 종가는 모두 100, 3월말은 X:110(+10%), Y:105(+5%), Z:101(+1%)
    close = pd.DataFrame({
        "X": [ 95.0, 100.0, 110.0],
        "Y": [ 95.0, 100.0, 105.0],
        "Z": [ 95.0, 100.0, 101.0],
    }, index=idx)

    # 다른 필드도 필요 형태만 채움
    o = close.copy(); h = close.copy(); l = close.copy(); a = close.copy(); v = pd.DataFrame(1, index=idx, columns=cols)
    wide = pd.concat({
        "open": o, "high": h, "low": l, "close": close, "adj_close": a, "volume": v
    }, axis=1)
    wide = wide.swaplevel(axis=1).sort_index(axis=1)
    return wide

def test_xs_momentum_topn_selects_top1():
    prices = make_prices_month_ends()
    strat = XSMomentumTopN(lookback_days=1, top_n=1, min_price=None)
    W = strat.build_weights(prices)

    # 월말 스냅샷 기준 Top1은 3월말에 X만 1.0, 그 외 0.0 이어야 함 (이후 ffill)
    assert abs(W.loc["2024-03-29", "X"] - 1.0) < 1e-8
    assert abs(W.loc["2024-03-29", ["Y", "Z"]].sum() - 0.0) < 1e-8

def test_sma_cross_eqw_signals():
    # 간단한 SMA 크로스: A는 항상 위(보유), B는 항상 아래(비보유)
    dates = pd.bdate_range("2024-04-01", periods=40)
    A = pd.Series(np.linspace(100, 120, len(dates)), index=dates)   # 우상향
    B = pd.Series(np.linspace(120, 100, len(dates)), index=dates)   # 우하향
    close = pd.DataFrame({"A": A, "B": B}, index=dates)

    o = close.copy(); h = close.copy(); l = close.copy(); a = close.copy(); v = pd.DataFrame(1, index=dates, columns=["A","B"])
    prices = pd.concat({"open":o,"high":h,"low":l,"close":close,"adj_close":a,"volume":v}, axis=1)
    prices = prices.swaplevel(axis=1).sort_index(axis=1)

    strat = SMACrossEqualWeight(fast=5, slow=20)
    W = strat.build_weights(prices)

    # 충분한 기간 이후에는 A만 1.0, B는 0.0에 가까워야 함 (보유 종목 균등 → A=1.0)
    assert W.iloc[25:]["A"].mean() > 0.95
    assert W.iloc[25:]["B"].mean() < 0.05
