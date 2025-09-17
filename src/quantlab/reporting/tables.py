# src/quantlab/reporting/tables.py
from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def daily_returns(result: Dict[str, pd.DataFrame]) -> pd.Series:
    eq = result["equity"]["equity"].astype(float)
    r = eq.pct_change().fillna(0.0)
    r.index.name = "date"
    r.name = "daily_return"
    return r

def cum_return_series(result: Dict[str, pd.DataFrame]) -> pd.Series:
    r = daily_returns(result)
    cr = (1 + r).cumprod() - 1
    cr.name = "cum_return"
    return cr

def monthly_returns_table(result: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    r = daily_returns(result)
    m = (1 + r).resample("M").prod() - 1
    tbl = m.to_frame("ret")
    tbl["YYYY"] = tbl.index.year
    tbl["MM"] = tbl.index.month
    pivot = tbl.pivot(index="YYYY", columns="MM", values="ret").sort_index()
    pivot.columns = [f"{m:02d}" for m in pivot.columns]
    return pivot

def yearly_returns_table(result: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    r = daily_returns(result)
    y = (1 + r).resample("Y").prod() - 1
    y.index = y.index.year
    y.name = "ret"
    return y.to_frame()

def summary_stats(result: Dict[str, pd.DataFrame], risk_free: float = 0.0) -> pd.Series:
    """간단 요약(연환산 수익/변동성/샤프, MDD 등)."""
    r = daily_returns(result)
    cr = cum_return_series(result)
    ann_factor = 252.0
    mu = r.mean() * ann_factor
    vol = r.std(ddof=0) * np.sqrt(ann_factor)
    rf = risk_free
    sharpe = (mu - rf) / (vol if vol != 0 else np.nan)

    eq = result["equity"]["equity"].astype(float)
    peak = eq.cummax()
    mdd = (eq / peak - 1.0).min()

    stats = pd.Series({
        "CAGR": mu,
        "AnnVol": vol,
        "Sharpe": sharpe,
        "MaxDrawdown": mdd,
        "EndCumReturn": cr.iloc[-1] if len(cr) else np.nan,
    })
    return stats

def save_tables(result: Dict[str, pd.DataFrame], out_dir: str | Path) -> Dict[str, Path]:
    out = {}
    out_dir = _ensure_dir(out_dir)

    monthly = monthly_returns_table(result)
    yearly = yearly_returns_table(result)
    summary = summary_stats(result)

    monthly_path = out_dir / "monthly_returns.csv"
    yearly_path = out_dir / "yearly_returns.csv"
    summary_path = out_dir / "summary.csv"

    monthly.to_csv(monthly_path, encoding="utf-8-sig")
    yearly.to_csv(yearly_path, encoding="utf-8-sig")
    summary.to_frame("value").to_csv(summary_path, encoding="utf-8-sig")

    out["monthly_returns"] = monthly_path
    out["yearly_returns"] = yearly_path
    out["summary"] = summary_path
    return out
