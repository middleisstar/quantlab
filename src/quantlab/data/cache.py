# src/quantlab/data/cache.py
from __future__ import annotations
from pathlib import Path
from typing import Optional
import pandas as pd

try:
    import duckdb  # 선택 사용
except Exception:
    duckdb = None  # 타입만 유지

CURATED_DIR = Path("data/curated")
DUCKDB_PATH = Path("data/duckdb/market.duckdb")

def ticker_parquet_path(ticker: str) -> Path:
    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    return CURATED_DIR / f"{ticker}.parquet"

def read_curated_parquet(ticker: str) -> Optional[pd.DataFrame]:
    p = ticker_parquet_path(ticker)
    if p.exists():
        df = pd.read_parquet(p)
        # 보정: date 인덱스/컬럼 표준화
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")
        df.index = pd.to_datetime(df.index)
        return df.sort_index()
    return None

def write_curated_parquet(ticker: str, df: pd.DataFrame) -> Path:
    p = ticker_parquet_path(ticker)
    out = df.copy()
    if out.index.name != "date":
        out = out.rename_axis("date")
    out.to_parquet(p)
    return p

def upsert_duckdb_prices(prices_df: pd.DataFrame) -> None:
    """선택 기능: DuckDB에 prices 테이블로 적재(존재 시 append)."""
    if duckdb is None:
        return
    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DUCKDB_PATH))
    # 테이블 없으면 생성
    con.execute("""
        CREATE TABLE IF NOT EXISTS prices(
            date DATE, ticker VARCHAR,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, adj_close DOUBLE, volume BIGINT
        );
    """)
    # DataFrame → 임시 뷰 → insert
    tmp = prices_df.reset_index().rename(columns={"index": "date"})
    con.register("tmp_df", tmp)
    con.execute("""
        INSERT INTO prices
        SELECT CAST(date AS DATE), ticker, open, high, low, close, adj_close, CAST(volume AS BIGINT)
        FROM tmp_df
    """)
    con.close()
