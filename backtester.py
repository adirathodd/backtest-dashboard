"""
Backtesting engine.
Simulates trades based on signal series and tracks portfolio value over time.
"""

import pandas as pd
import numpy as np
from typing import Tuple


def run_backtest(
    strategy_df: pd.DataFrame,
    initial_capital: float = 10_000.0,
    stop_loss_pct: float = 0.0,
    take_profit_pct: float = 0.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simulate a long-only strategy from a signal DataFrame.

    Parameters
    ----------
    strategy_df : pd.DataFrame
        Must contain columns: 'price', 'signal' (1=Buy, -1=Sell, 0=Hold).
        May contain additional indicator columns (passed through).
    initial_capital : float
        Starting cash balance.
    stop_loss_pct : float
        If > 0, close position when price falls this % below entry price.
    take_profit_pct : float
        If > 0, close position when price rises this % above entry price.

    Returns
    -------
    portfolio_df : pd.DataFrame
        Index = dates. Columns: cash, shares, portfolio_value, buy_hold_value.
    trade_log : pd.DataFrame
        One row per executed trade: date, action, price, shares, portfolio_value.
    """
    df = strategy_df.copy()
    prices = df["price"]

    cash = initial_capital
    shares = 0.0
    entry_price = None
    trade_log_rows = []

    portfolio_values = []
    cash_values = []
    shares_values = []

    for date, row in df.iterrows():
        price = row["price"]
        signal = row["signal"]

        # Check stop loss / take profit before strategy signal
        if shares > 0 and entry_price is not None:
            sl_triggered = (
                stop_loss_pct > 0
                and price <= entry_price * (1 - stop_loss_pct / 100)
            )
            tp_triggered = (
                take_profit_pct > 0
                and price >= entry_price * (1 + take_profit_pct / 100)
            )

            if sl_triggered or tp_triggered:
                action_label = "SELL (SL)" if sl_triggered else "SELL (TP)"
                cash = shares * price
                trade_log_rows.append(
                    {
                        "Date": date,
                        "Action": action_label,
                        "Price": round(price, 4),
                        "Shares": round(shares, 6),
                        "Portfolio Value": round(cash, 2),
                    }
                )
                shares = 0.0
                entry_price = None

                portfolio_value = cash + shares * price
                portfolio_values.append(portfolio_value)
                cash_values.append(cash)
                shares_values.append(shares)
                continue

        # Execute trade at today's signal (simplified: use same-bar close)
        if signal == 1 and cash > 0 and shares == 0:
            # Buy: invest all available cash
            shares = cash / price
            entry_price = price
            cash = 0.0
            trade_log_rows.append(
                {
                    "Date": date,
                    "Action": "BUY",
                    "Price": round(price, 4),
                    "Shares": round(shares, 6),
                    "Portfolio Value": round(shares * price + cash, 2),
                }
            )

        elif signal == -1 and shares > 0:
            # Sell: liquidate entire position
            cash = shares * price
            trade_log_rows.append(
                {
                    "Date": date,
                    "Action": "SELL",
                    "Price": round(price, 4),
                    "Shares": round(shares, 6),
                    "Portfolio Value": round(cash, 2),
                }
            )
            shares = 0.0
            entry_price = None

        portfolio_value = cash + shares * price
        portfolio_values.append(portfolio_value)
        cash_values.append(cash)
        shares_values.append(shares)

    portfolio_df = df.copy()
    portfolio_df["cash"] = cash_values
    portfolio_df["shares"] = shares_values
    portfolio_df["portfolio_value"] = portfolio_values

    # Buy & Hold benchmark: invest full capital at first available price
    first_price = prices.iloc[0]
    bh_shares = initial_capital / first_price
    portfolio_df["buy_hold_value"] = bh_shares * prices

    trade_log = pd.DataFrame(trade_log_rows)
    if not trade_log.empty:
        trade_log = trade_log.set_index("Date")

    return portfolio_df, trade_log
