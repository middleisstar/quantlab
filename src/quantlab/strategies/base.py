# src/quantlab/strategies/base.py
from abc import ABC, abstractmethod
import pandas as pd

class Strategy(ABC):
    @abstractmethod
    def build_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        """입력: prices MultiIndex (field, ticker)
           출력: target_weights DataFrame (index=date, columns=tickers, values in [0,1])"""
        ...
