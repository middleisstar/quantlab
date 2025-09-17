# src/quantlab/reporting/quantstats_adapter.py
from __future__ import annotations
from pathlib import Path
from typing import Optional, Dict

import pandas as pd

def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def _to_returns(equity: pd.Series) -> pd.Series:
    r = equity.astype(float).pct_change().fillna(0.0)
    r.index.name = "date"
    r.name = "strategy"
    return r

def save_quantstats_report(
    result: Dict[str, pd.DataFrame],
    out_dir: str | Path,
    benchmark: Optional[pd.Series] = None,
    title: str = "Strategy Report"
) -> Optional[Path]:
    """
    quantstats가 설치되어 있으면 HTML 리포트를 생성.
    benchmark: 일별 수익률 또는 지수 가격(자동 변환 시도)
    """
    try:
        import quantstats as qs
    except Exception:
        # quantstats 미설치면 생략
        return None

    out_dir = _ensure_dir(out_dir)
    eq = result["equity"]["equity"]
    strat_r = _to_returns(eq)

    # 벤치마크 처리: 가격이면 수익률로 변환
    bm_r = None
    if benchmark is not None:
        s = benchmark.copy()
        if s.abs().max() > 2:  # 대략 가격처럼 보이면
            s = s.astype(float).pct_change().fillna(0.0)
        s.name = "benchmark"
        bm_r = s

    html_path = Path(out_dir) / "quantstats_report.html"

    if bm_r is not None:
        qs.reports.html(strat_r, benchmark=bm_r, title=title, output=html_path)
    else:
        qs.reports.html(strat_r, title=title, output=html_path)

    return html_path
