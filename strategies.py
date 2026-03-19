"""
Strategy implementations for the backtesting dashboard.
Each strategy returns a Series of signals: 1 = Buy, -1 = Sell, 0 = Hold.
"""

import pandas as pd
import numpy as np


def compute_ma_crossover(prices: pd.Series, fast_window: int = 10, slow_window: int = 50) -> pd.DataFrame:
    """
    Moving Average Crossover Strategy.
    Buy when fast MA crosses above slow MA.
    Sell when fast MA crosses below slow MA.
    """
    df = pd.DataFrame(index=prices.index)
    df["price"] = prices
    df["fast_ma"] = prices.rolling(window=fast_window, min_periods=fast_window).mean()
    df["slow_ma"] = prices.rolling(window=slow_window, min_periods=slow_window).mean()

    df["signal"] = 0
    # Fast MA above slow MA => bullish zone
    df["above"] = (df["fast_ma"] > df["slow_ma"]).astype(int)
    # Crossover: transition from 0->1 is a buy signal, 1->0 is a sell signal
    df["cross"] = df["above"].diff()
    df.loc[df["cross"] == 1, "signal"] = 1   # Buy
    df.loc[df["cross"] == -1, "signal"] = -1  # Sell

    df = df.drop(columns=["above", "cross"])
    return df.dropna(subset=["fast_ma", "slow_ma"])


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI indicator."""
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_rsi_strategy(
    prices: pd.Series,
    rsi_period: int = 14,
    oversold: float = 30.0,
    overbought: float = 70.0,
) -> pd.DataFrame:
    """
    RSI Strategy.
    Buy when RSI crosses above the oversold threshold (from below).
    Sell when RSI crosses below the overbought threshold (from above).
    """
    df = pd.DataFrame(index=prices.index)
    df["price"] = prices
    df["rsi"] = compute_rsi(prices, period=rsi_period)

    df["signal"] = 0

    rsi = df["rsi"]
    # Buy: RSI was below oversold and now crosses above it
    buy_condition = (rsi.shift(1) < oversold) & (rsi >= oversold)
    # Sell: RSI was above overbought and now crosses below it
    sell_condition = (rsi.shift(1) > overbought) & (rsi <= overbought)

    df.loc[buy_condition, "signal"] = 1
    df.loc[sell_condition, "signal"] = -1

    return df.dropna(subset=["rsi"])


def compute_bollinger_bands(
    prices: pd.Series, window: int = 20, num_std: float = 2.0
) -> pd.DataFrame:
    """
    Bollinger Bands Strategy.
    Buy when price crosses below the lower band.
    Sell when price crosses above the upper band.
    """
    df = pd.DataFrame(index=prices.index)
    df["price"] = prices
    df["mid"] = prices.rolling(window=window, min_periods=window).mean()
    df["std"] = prices.rolling(window=window, min_periods=window).std()
    df["upper"] = df["mid"] + num_std * df["std"]
    df["lower"] = df["mid"] - num_std * df["std"]

    df["signal"] = 0

    # Buy: price crosses below lower band (price < lower while prev price >= lower)
    buy_condition = (prices.shift(1) >= df["lower"].shift(1)) & (prices < df["lower"])
    # Sell: price crosses above upper band (price > upper while prev price <= upper)
    sell_condition = (prices.shift(1) <= df["upper"].shift(1)) & (prices > df["upper"])

    df.loc[buy_condition, "signal"] = 1
    df.loc[sell_condition, "signal"] = -1

    df = df.drop(columns=["std"])
    return df.dropna(subset=["mid"])
