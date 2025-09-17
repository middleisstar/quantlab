# src/quantlab/reporting/plots.py
from __future__ import annotations
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def _save_line(series: pd.Series, title: str, ylabel: str, out_path: Path) -> Path:
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(series.index, series.values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path

def plot_cum_return(result: Dict[str, pd.DataFrame], out_dir: str | Path) -> Path:
    out_dir = _ensure_dir(out_dir)
    eq = result["equity"]["equity"].astype(float)
    cr = (1 + eq.pct_change().fillna(0.0)).cumprod()
    cr.name = "cum_equity"
    return _save_line(cr, "Cumulative Equity (× initial cash)", "Multiple", Path(out_dir) / "cum_return.png")

def plot_drawdown(result: Dict[str, pd.DataFrame], out_dir: str | Path) -> Path:
    out_dir = _ensure_dir(out_dir)
    eq = result["equity"]["equity"].astype(float)
    peak = eq.cummax()
    dd = eq / peak - 1.0
    dd.name = "drawdown"
    return _save_line(dd, "Drawdown", "Drawdown", Path(out_dir) / "drawdown.png")

def plot_rolling_sharpe(result: Dict[str, pd.DataFrame], out_dir: str | Path, window: int = 63) -> Path:
    out_dir = _ensure_dir(out_dir)
    r = result["equity"]["equity"].astype(float).pct_change().fillna(0.0)
    mu = r.rolling(window).mean()
    sd = r.rolling(window).std(ddof=0).replace(0.0, np.nan)
    rs = (mu / sd).replace([np.inf, -np.inf], np.nan)
    rs.name = f"rolling_sharpe_{window}"
    return _save_line(rs, f"Rolling Sharpe ({window})", "Sharpe", Path(out_dir) / f"rolling_sharpe_{window}.png")

def save_plots(result: Dict[str, pd.DataFrame], out_dir: str | Path, sharpe_window: int = 63) -> Dict[str, Path]:
    out_dir = _ensure_dir(out_dir)
    return {
        "cum_return_png": plot_cum_return(result, out_dir),
        "drawdown_png": plot_drawdown(result, out_dir),
        "rolling_sharpe_png": plot_rolling_sharpe(result, out_dir, sharpe_window),
    }
