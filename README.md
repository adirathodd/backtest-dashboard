# Backtesting Dashboard

A professional-grade strategy backtesting dashboard built with Streamlit. Test trading strategies on historical data, optimize parameters, run Monte Carlo simulations, and analyze multi-asset portfolios — all in an interactive dark-themed UI.

## Features

### 📊 Single Backtest
- Three built-in strategies: **MA Crossover**, **RSI**, **Bollinger Bands**
- Configurable **Stop Loss** and **Take Profit** levels
- **Benchmark comparison** overlay (SPY, QQQ, DIA, IWM)
- Price chart with buy/sell signals, equity curve, drawdown chart, trade log
- **CSV export** for trade log and equity curve

### 🎲 Monte Carlo Simulation
- Bootstraps actual daily portfolio returns to simulate thousands of alternative equity paths
- Fan chart with percentile bands (5th/25th/50th/75th/95th)
- Final value distribution with profit/loss split coloring
- Key stats: probability of profit, VaR, median/mean outcomes

### 🔀 Multi-Ticker Comparison
- Run the same strategy across multiple tickers simultaneously
- Normalized equity curves (base = 100) for fair comparison
- Side-by-side metrics table

### 🔧 Parameter Optimization
- Sweep two strategy parameters across a configurable grid
- Heatmap of returns across all combinations
- Top-5 parameter combinations ranked by total return

### 🔬 Walk-Forward Testing
- Split data into in-sample (optimization) and out-of-sample (validation)
- Detects overfitting by comparing in-sample vs out-of-sample performance
- Combined equity curve with shaded out-of-sample region

### 💼 Portfolio Backtester
- Multi-asset portfolio with equal or custom weight allocation
- Combined equity curve with per-ticker overlays
- Allocation pie chart and per-ticker metrics breakdown

## Setup

**Requirements:** Python 3.11+

```bash
git clone https://github.com/adirathodd/backtest-dashboard.git
cd backtest-dashboard
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Usage

1. Set your **ticker**, **date range**, and **strategy** in the sidebar
2. Configure strategy parameters and optional stop loss / take profit
3. Click **▶ Run Backtest**
4. Explore results across the five tabs

## Project Structure

```
backtest-dashboard/
├── app.py          # Streamlit UI and chart builders
├── strategies.py   # MA Crossover, RSI, Bollinger Bands signal generation
├── backtester.py   # Portfolio simulation engine (with SL/TP support)
├── metrics.py      # Performance metrics (Sharpe, drawdown, win rate, etc.)
└── requirements.txt
```

## Disclaimer

For educational purposes only. Not financial advice.
