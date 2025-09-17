# src/quantlab/core/engine.py
from typing import Dict, List
import pandas as pd
import numpy as np
from .execution import ExecutionConfig

class PortfolioEngine:
    """
    prices: DataFrame with MultiIndex columns = (field, ticker) or (ticker, field)
            fields include: 'open','high','low','close','adj_close','volume'
    target_weights W: index=date, columns=tickers, row-sum <= 1 (remainder is cash)
    """
    def __init__(self, prices: pd.DataFrame, exec_cfg: ExecutionConfig, init_cash: float = 100_000_000):
        assert isinstance(prices.columns, pd.MultiIndex), "prices columns must be MultiIndex (field,ticker) or (ticker,field)"
        self.prices = prices.sort_index()
        self.exec = exec_cfg
        self.init_cash = float(init_cash)

    def _field(self, name: str, tickers: List[str]) -> pd.DataFrame:
        """
        Return subframe for field `name` across `tickers`, regardless of
        whether columns are ordered as (field,ticker) or (ticker,field).
        """
        cols = self.prices.columns
        for lvl in range(cols.nlevels):
            if any(lbl == name for lbl in cols.get_level_values(lvl).unique()):
                df = self.prices.xs(name, level=lvl, axis=1)
                if tickers is not None:
                    df = df.loc[:, tickers]
                return df.astype(float)
        raise KeyError(f"Cannot find field '{name}' in prices columns")

    def simulate(self, target_weights: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        tickers = list(target_weights.columns)
        idx = self.prices.index

        close = self._field("close", tickers).reindex(index=idx).ffill()
        openp = self._field("open", tickers).reindex(index=idx).ffill()

        dates = close.index
        equity = pd.Series(index=dates, dtype=float, name="equity")
        weights_realized = pd.DataFrame(0.0, index=dates, columns=tickers)
        holdings_value = pd.DataFrame(0.0, index=dates, columns=tickers)
        trades = []

        # --- initialize ---
        equity.iloc[0] = self.init_cash
        cash = self.init_cash

        # align/clean W
        W = target_weights.reindex(dates).ffill().fillna(0.0).clip(lower=0.0)
        last_weights = pd.Series(0.0, index=tickers)

        # If we rebalance at close, assume day-0 close already matches W[day0]
        if self.exec.fill_on == "close":
            if dates[0] in W.index:
                w0 = W.loc[dates[0]].fillna(0.0)
                last_weights = w0.copy()
                # cash is the remainder not invested
                cash = self.init_cash * max(0.0, 1.0 - float(w0.sum()))

        for i in range(1, len(dates)):
            d_prev, d = dates[i - 1], dates[i]
            port_val_prev = equity.loc[d_prev]

            # previous & today's target weights (filled)
            W_prev = (W.loc[d_prev] if d_prev in W.index else pd.Series(0.0, index=tickers)).fillna(0.0)
            W_today = (W.loc[d] if d in W.index else pd.Series(0.0, index=tickers)).fillna(0.0)

            if self.exec.fill_on == "next_open":
                # --- Rebalance at today's open, evaluate at today's close ---
                exec_price = openp.loc[d]  # fill price at open
                ret_exec_to_close = (close.loc[d] / exec_price).replace([np.inf, -np.inf], np.nan).fillna(1.0)

                # Rebalance using yesterday's portfolio value to W_prev
                curr_value_each = last_weights * port_val_prev
                target_value_each = W_prev * port_val_prev

                turnover_notional = (target_value_each - curr_value_each).abs().sum()
                trade_cost = turnover_notional * self.exec.total_cost_frac

                cash = port_val_prev - target_value_each.sum() - trade_cost

                todays_value_each = target_value_each * ret_exec_to_close
                equity.loc[d] = todays_value_each.sum() + cash

                tot = max(equity.loc[d], 1e-12)
                weights_realized.loc[d] = (todays_value_each / tot).reindex(tickers).fillna(0.0)
                holdings_value.loc[d] = todays_value_each.reindex(tickers).fillna(0.0)

            else:
                # --- Rebalance at today's close (close-to-close model) ---
                # Grow yesterday's holdings by today's close/prev close
                ret_close_to_close = (close.loc[d] / close.loc[d_prev]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
                value_each_pre = (last_weights * port_val_prev) * ret_close_to_close

                # portfolio value before close-rebalance (including existing cash)
                port_val_pre = value_each_pre.sum() + cash

                # At close, set to W_today
                target_value_each_close = W_today * port_val_pre

                turnover_notional = (target_value_each_close - value_each_pre).abs().sum()
                trade_cost = turnover_notional * self.exec.total_cost_frac

                cash = port_val_pre - target_value_each_close.sum() - trade_cost
                equity.loc[d] = target_value_each_close.sum() + cash  # == port_val_pre - trade_cost

                tot = max(equity.loc[d], 1e-12)
                weights_realized.loc[d] = (target_value_each_close / tot).reindex(tickers).fillna(0.0)
                holdings_value.loc[d] = target_value_each_close.reindex(tickers).fillna(0.0)

            last_weights = weights_realized.loc[d]

            trades.append({
                "date": d,
                "turnover": float(turnover_notional / max(port_val_prev, 1e-12)),
                "fee": float(trade_cost),
                "cash": float(cash),
            })

        trades_df = pd.DataFrame(trades).set_index("date") if trades else pd.DataFrame(columns=["turnover", "fee", "cash"])
        return {
            "equity": equity.to_frame(),
            "weights": weights_realized,
            "holdings_value": holdings_value,
            "trades": trades_df,
        }
