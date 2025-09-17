# src/quantlab/data/pykrx_provider.py
from __future__ import annotations
from typing import List, Dict
import time

import numpy as np
import pandas as pd
from pykrx import stock

from .base import DataProvider
from .cache import read_curated_parquet, write_curated_parquet, upsert_duckdb_prices
from ..core.registry import register_provider

def _to_ymd(s: str) -> str:
    return s.replace("-", "")

def _standardize_cols(df: pd.DataFrame) -> pd.DataFrame:
    """pykrx OHLCV → 표준 컬럼명으로 치환 + dtype 정리"""
    mapping = {"시가":"open","고가":"high","저가":"low","종가":"close","거래량":"volume"}
    df = df.rename(columns=mapping)
    # 필요한 컬럼만, 누락은 채움
    for c in ["open","high","low","close","volume"]:
        if c not in df.columns: df[c] = np.nan
    # 타입 정리
    for c in ["open","high","low","close","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # 인덱스 정리
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    # adj_close: 국내는 pykrx에서 수정주가 별도 API가 까다롭기에 우선 close로 동일 설정(확장 가능)
    df["adj_close"] = df["close"]
    return df[["open","high","low","close","adj_close","volume"]]

@register_provider("pykrx")
class PyKrxProvider(DataProvider):
    """국내 주식 일봉 데이터 공급자.
    - 우선 data/curated/{ticker}.parquet 캐시를 사용
    - 캐시에 없으면 pykrx에서 다운로드 후 캐시 저장
    - 반환: MultiIndex columns = (field, ticker)
    """

    def __init__(self, sleep_sec: float = 0.3, use_duckdb: bool = False):
        self.sleep_sec = sleep_sec
        self.use_duckdb = use_duckdb

    def _fetch_one(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """pykrx에서 한 종목 다운로드 + 표준화"""
        df = stock.get_market_ohlcv_by_date(_to_ymd(start), _to_ymd(end), ticker)
        if df is None or len(df) == 0:
            # 빈 데이터라도 표준 스키마로 반환
            out = pd.DataFrame(columns=["open","high","low","close","adj_close","volume"])
            out.index = pd.DatetimeIndex([], name="date")
            return out
        return _standardize_cols(df)

    def _load_or_fetch(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """curated 캐시 우선 → 없으면 fetch → 저장"""
        cached = read_curated_parquet(ticker)
        if cached is not None:
            # 범위 슬라이스(부족하면 나중에 증분 fetch 로직 추가 가능)
            df = cached.loc[(cached.index >= start) & (cached.index <= end)].copy()
            # 캐시에 없는 최신 구간이 필요하면, 간단히 fetch해서 concat (선택 구현)
            if df.empty or df.index.min() > pd.to_datetime(start) or df.index.max() < pd.to_datetime(end):
                fetched = _standardize_cols(
                    stock.get_market_ohlcv_by_date(_to_ymd(start), _to_ymd(end), ticker)
                )
                if fetched is not None and not fetched.empty:
                    merged = pd.concat([cached, fetched]).sort_index().drop_duplicates()
                    write_curated_parquet(ticker, merged)
                    return merged.loc[(merged.index >= start) & (merged.index <= end)].copy()
            return df

        # 캐시가 없으면 새로 다운로드
        fetched = self._fetch_one(ticker, start, end)
        if not fetched.empty:
            write_curated_parquet(ticker, fetched)
        return fetched

    def get_prices(self, tickers: List[str], start: str, end: str) -> pd.DataFrame:
        frames: Dict[str, pd.DataFrame] = {}
        for i, t in enumerate(tickers):
            df = self._load_or_fetch(t, start, end)
            frames[t] = df
            # API 서버 부담 완화
            if i < len(tickers)-1 and self.sleep_sec > 0:
                time.sleep(self.sleep_sec)

        # 인덱스(거래일) 합집합으로 정렬
        union_index = sorted(set().union(*[df.index for df in frames.values()]))
        union_index = pd.DatetimeIndex(union_index, name="date")

        # 종목별 프레임을 같은 인덱스로 리인덱스/ffill
        for t in tickers:
            frames[t] = frames[t].reindex(union_index).ffill()

        # wide form 결합: columns (field, ticker)
        wide = pd.concat(frames, axis=1)           # columns: ticker -> field
        wide = wide.swaplevel(axis=1).sort_index(axis=1)  # (field, ticker)
        wide = wide.sort_index()

        # (선택) DuckDB에 적재
        if self.use_duckdb:
            # prices 테이블 스키마에 맞게 long form으로 변환
            long = (
                wide.stack(level=1)
                    .reset_index()
                    .rename(columns={"level_0": "date", "level_1": "ticker"})
            )
            upsert_duckdb_prices(long)

        return wide
