# src/quantlab/data/universe.py
from __future__ import annotations
from typing import List
from datetime import datetime
from pykrx import stock

def kospi200(date: str | None = None) -> List[str]:
    """
    KOSPI200 구성 종목 코드 리스트 반환.
    date: "YYYY-MM-DD" (None이면 오늘)
    """
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")
    ymd = date.replace("-", "")
    codes = stock.get_index_portfolio_deposit_file("1028", ymd)  # 1028=KOSPI200
    # pykrx는 str 코드 리스트 반환(이미 6자리). 그대로 사용.
    return list(codes)
