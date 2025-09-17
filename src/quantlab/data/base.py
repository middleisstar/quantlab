# src/quantlab/data/base.py
from abc import ABC, abstractmethod
from typing import List
import pandas as pd

class DataProvider(ABC):
    @abstractmethod
    def get_prices(self, tickers: List[str], start: str, end: str) -> pd.DataFrame:
        """
        반환 형식:
          - index: DatetimeIndex(거래일)
          - columns: MultiIndex (field, ticker)
            field ∈ {'open','high','low','close','adj_close','volume'}
        """
        ...
