"""
Performance metrics calculations for the backtesting dashboard.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any


def compute_metrics(
    portfolio_df: pd.DataFrame,
    trade_log: pd.DataFrame,
    initial_capital: float,
    risk_free_rate: float = 0.04,
) -> Dict[str, Any]:
    """
    Compute standard backtesting performance metrics.

    Parameters
    ----------
    portfolio_df : pd.DataFrame
        Must contain 'portfolio_value' column with index as dates.
    trade_log : pd.DataFrame
        Trade log returned by the backtester.
    initial_capital : float
        Starting capital.
    risk_free_rate : float
        Annual risk-free rate for Sharpe ratio calculation (default 4%).

    Returns
    -------
    dict with the following keys:
        total_return_pct, annualized_return_pct, sharpe_ratio,
        max_drawdown_pct, win_rate_pct, num_trades, final_value,
        buy_hold_return_pct
    """
    pv = portfolio_df["portfolio_value"]
    bh = portfolio_df["buy_hold_value"]

    final_value = pv.iloc[-1]
    total_return = (final_value - initial_capital) / initial_capital

    # Annualized return
    num_days = (pv.index[-1] - pv.index[0]).days
    years = max(num_days / 365.25, 1 / 365.25)
    annualized_return = (1 + total_return) ** (1 / years) - 1

    # Daily returns
    daily_returns = pv.pct_change().dropna()

    # Sharpe ratio (annualized)
    daily_rf = (1 + risk_free_rate) ** (1 / 252) - 1
    excess_returns = daily_returns - daily_rf
    sharpe_ratio = (
        (excess_returns.mean() / excess_returns.std()) * np.sqrt(252)
        if excess_returns.std() > 0
        else 0.0
    )

    # Maximum drawdown
    rolling_max = pv.cummax()
    drawdown = (pv - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    # Win rate from trade log
    win_rate = _compute_win_rate(trade_log)
    num_trades = _count_trades(trade_log)

    # Buy & Hold return
    bh_return = (bh.iloc[-1] - initial_capital) / initial_capital

    return {
        "total_return_pct": round(total_return * 100, 2),
        "annualized_return_pct": round(annualized_return * 100, 2),
        "sharpe_ratio": round(sharpe_ratio, 3),
        "max_drawdown_pct": round(max_drawdown * 100, 2),
        "win_rate_pct": round(win_rate * 100, 2),
        "num_trades": num_trades,
        "final_value": round(final_value, 2),
        "buy_hold_return_pct": round(bh_return * 100, 2),
    }


def _is_sell_action(action: str) -> bool:
    """Return True for any sell action (SELL, SELL (SL), SELL (TP))."""
    return action in ("SELL", "SELL (SL)", "SELL (TP)")


def _count_trades(trade_log: pd.DataFrame) -> int:
    """Count the number of completed round-trip trades."""
    if trade_log.empty:
        return 0
    buys = (trade_log["Action"] == "BUY").sum()
    sells = trade_log["Action"].apply(_is_sell_action).sum()
    return min(buys, sells)


def _compute_win_rate(trade_log: pd.DataFrame) -> float:
    """
    Compute win rate as fraction of profitable round-trip trades.
    A trade is profitable if sell price > buy price.
    """
    if trade_log.empty:
        return 0.0

    buys = trade_log[trade_log["Action"] == "BUY"]["Price"].reset_index(drop=True)
    sells = trade_log[trade_log["Action"].apply(_is_sell_action)]["Price"].reset_index(drop=True)

    num_pairs = min(len(buys), len(sells))
    if num_pairs == 0:
        return 0.0

    wins = (sells.iloc[:num_pairs].values > buys.iloc[:num_pairs].values).sum()
    return wins / num_pairs
