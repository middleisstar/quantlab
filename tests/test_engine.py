# tests/test_engine.py
import numpy as np
import pandas as pd

from quantlab.core.engine import PortfolioEngine
from quantlab.core.execution import ExecutionConfig

def make_prices(dates, tickers):
    """
    MultiIndex(columns=(field,ticker)) 형태의 합성 OHLCV 생성.
    A: 매일 +1% 상승, B: 횡보.
    open=close로 맞춰 intra-day 수익률 0 (fill_on='close' 테스트에 유리).
    """
    fields = ["open", "high", "low", "close", "adj_close", "volume"]
    data = {}
    for t in tickers:
        base = 100.0
        if t == "A":
            closes = [base * (1.01) ** i for i in range(len(dates))]
        else:
            closes = [base for _ in range(len(dates))]
        df = pd.DataFrame({
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "adj_close": closes,
            "volume": np.ones(len(dates)),
        }, index=dates)
        data[t] = df[fields]
    wide = pd.concat(data, axis=1)              # columns: ticker -> field
    wide = wide.swaplevel(axis=1).sort_index(axis=1)  # (field, ticker)
    return wide

def test_engine_constant_weights_close_fill_no_costs():
    dates = pd.bdate_range("2024-01-01", periods=5)  # 5 영업일 → 4 구간
    tickers = ["A", "B"]
    prices = make_prices(dates, tickers)

    # 타겟 비중: 항상 A=0.5, B=0.5
    W = pd.DataFrame(0.5, index=dates, columns=tickers)

    # 룩어헤드 방지 있지만 fill_on='close' + 고정비중 → 포트폴리오 일수익 = 0.5*rA + 0.5*rB
    exec_cfg = ExecutionConfig(fill_on="close", fee_bps=0.0, slippage_bps=0.0)
    engine = PortfolioEngine(prices, exec_cfg, init_cash=100.0)
    result = engine.simulate(W)

    eq = result["equity"]["equity"]
    # A는 매일 +1%, B는 0% → 포트폴리오 일수익 0.5%
    expected_last = 100.0 * ((1.0 + 0.005) ** (len(dates) - 1))
    assert np.isclose(eq.iloc[-1], expected_last, rtol=1e-8)

    # 실현 비중이 대체로 0.5에 가깝다(종가 평가 비중)
    w = result["weights"]
    assert (w.columns.tolist() == tickers)
    # 첫 날 제외하고 모두 0.5 근처
    assert np.allclose(w.iloc[1:].values, 0.5, atol=1e-8)

def test_engine_outputs_shapes():
    dates = pd.bdate_range("2024-02-01", periods=6)
    tickers = ["A", "B"]
    prices = make_prices(dates, tickers)
    W = pd.DataFrame([ [0.6, 0.4] ] * len(dates), index=dates, columns=tickers)

    engine = PortfolioEngine(prices, ExecutionConfig(fill_on="close", fee_bps=0.0, slippage_bps=0.0), init_cash=1_000.0)
    result = engine.simulate(W)

    assert set(result.keys()) == {"equity", "weights", "holdings_value", "trades"}
    assert list(result["weights"].columns) == tickers
    assert result["equity"].shape[0] == len(dates)
    assert result["trades"].shape[0] == len(dates) - 1  # 첫 날은 거래 없음
