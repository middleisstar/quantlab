# tests/test_metrics.py
import numpy as np
import pandas as pd

from quantlab.core.metrics import DailyReturn, CumReturn, Drawdown, RollingSharpe63
from quantlab.core.engine import PortfolioEngine
from quantlab.core.execution import ExecutionConfig

def make_simple_result():
    # 간단 엔진 실행으로 result 생성 (fill_on='close', 비용 0)
    dates = pd.bdate_range("2024-05-01", periods=6)
    # Ticker C: 매일 +2%, D: 0%
    def prices_for(ticker):
        base = 100.0
        if ticker == "C":
            closes = [base * (1.02) ** i for i in range(len(dates))]
        else:
            closes = [base for _ in range(len(dates))]
        df = pd.DataFrame({
            "open": closes, "high": closes, "low": closes,
            "close": closes, "adj_close": closes, "volume": 1
        }, index=dates)
        return df

    data = {"C": prices_for("C"), "D": prices_for("D")}
    wide = pd.concat(data, axis=1).swaplevel(axis=1).sort_index(axis=1)

    # 50/50 고정 비중
    W = pd.DataFrame(0.5, index=dates, columns=["C","D"])

    eng = PortfolioEngine(wide, ExecutionConfig(fill_on="close", fee_bps=0.0, slippage_bps=0.0), init_cash=100.0)
    res = eng.simulate(W)
    return res

def test_metrics_shapes_and_values():
    result = make_simple_result()

    dr = DailyReturn().series(result)
    cr = CumReturn().series(result)
    dd = Drawdown().series(result)
    rs = RollingSharpe63().series(result)

    # 길이/인덱스 정합
    n = len(result["equity"])
    assert len(dr) == n
    assert len(cr) == n
    assert len(dd) == n
    assert len(rs) == n

    # 첫날 수익률은 0.0 (초기화)
    assert abs(dr.iloc[0] - 0.0) < 1e-12

    # 누적수익은 증가(마지막 값 > 0)
    assert cr.iloc[-1] > 0.0

    # 드로다운은 항상 ≤ 0
    assert (dd <= 0.0).all()

    # 롤링 샤프: 윈도우 부족 구간은 NaN 포함 가능
    assert rs.isna().sum() > 0
