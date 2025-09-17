# src/quantlab/core/rebal.py
import pandas as pd
import numpy as np

def month_end_dates(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(index=idx, data=idx)
    return s[s.dt.is_month_end].index

def week_end_dates(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    # 금요일을 주말로 간주
    s = pd.Series(index=idx, data=idx)
    return s[s.dt.weekday == 4].index

def normalize_rows(df: pd.DataFrame, eps: float = 1e-12) -> pd.DataFrame:
    s = df.sum(axis=1)
    s = s.mask(s.abs() < eps, np.nan)
    out = df.div(s, axis=0)
    return out.fillna(0.0)
