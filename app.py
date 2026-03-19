"""
Backtesting Dashboard — main Streamlit application.
"""

import datetime
import io
import itertools
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

from backtester import run_backtest
from metrics import compute_metrics
from strategies import (
    compute_bollinger_bands,
    compute_ma_crossover,
    compute_rsi_strategy,
)

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Backtesting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Main background */
    .stApp { background-color: #0f1117; color: #e0e0e0; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 16px 20px;
    }
    [data-testid="stMetricLabel"] { color: #8b949e !important; font-size: 13px; }
    [data-testid="stMetricValue"] { color: #e6edf3 !important; font-size: 24px; font-weight: 700; }
    [data-testid="stMetricDelta"] { font-size: 13px; }

    /* Section headers */
    .section-header {
        font-size: 18px;
        font-weight: 600;
        color: #e6edf3;
        margin-top: 8px;
        margin-bottom: 4px;
        border-bottom: 1px solid #30363d;
        padding-bottom: 6px;
    }

    /* Divider */
    hr { border-color: #30363d; }

    /* Buttons */
    .stButton > button {
        background-color: #238636;
        color: #ffffff;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        width: 100%;
        padding: 10px 0;
        font-size: 15px;
        transition: background-color 0.2s;
    }
    .stButton > button:hover { background-color: #2ea043; }

    /* Input fields */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stSelectbox > div > div {
        background-color: #21262d !important;
        color: #e6edf3 !important;
        border: 1px solid #30363d !important;
        border-radius: 6px;
    }

    /* Dataframe */
    [data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }

    /* Streamlit default color overrides */
    .stMarkdown p, .stMarkdown li { color: #c9d1d9; }

    /* Progress bar — disable all transitions/animations so updates render cleanly */
    [data-testid="stProgressBar"] div,
    [data-testid="stProgressBar"] > div,
    .stProgress div, .stProgress > div {
        transition: none !important;
        animation: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ──────────────────────────────────────────────────────────────────────────────
if "tab1_results" not in st.session_state:
    st.session_state.tab1_results = None
if "tab2_results" not in st.session_state:
    st.session_state.tab2_results = None
if "tab3_results" not in st.session_state:
    st.session_state.tab3_results = None
if "tab4_results" not in st.session_state:
    st.session_state.tab4_results = None
if "tab5_results" not in st.session_state:
    st.session_state.tab5_results = None
if "monte_carlo_results" not in st.session_state:
    st.session_state.monte_carlo_results = None
if "run_params" not in st.session_state:
    st.session_state.run_params = None

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
PLOTLY_TEMPLATE = "plotly_dark"
PLOTLY_BG = "#0f1117"
PLOTLY_PAPER_BG = "#0f1117"

BENCHMARK_COLORS = {
    "SPY": "#f0883e",
    "QQQ": "#bc8cff",
    "DIA": "#56d364",
    "IWM": "#e3b341",
}


def _fig_layout(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#e6edf3")),
        paper_bgcolor=PLOTLY_PAPER_BG,
        plot_bgcolor=PLOTLY_BG,
        font=dict(color="#c9d1d9"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#30363d", borderwidth=1),
        margin=dict(l=60, r=30, t=50, b=50),
        xaxis=dict(gridcolor="#21262d", zerolinecolor="#30363d"),
        yaxis=dict(gridcolor="#21262d", zerolinecolor="#30363d"),
    )
    return fig


@st.cache_data(show_spinner=False)
def fetch_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance."""
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        return pd.DataFrame()
    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    return df


def compute_strategy(strategy: str, prices: pd.Series, params_dict: dict) -> pd.DataFrame:
    """Dispatch strategy computation based on strategy name and params dict."""
    if strategy == "MA Crossover":
        return compute_ma_crossover(
            prices,
            fast_window=params_dict.get("fast_window", 10),
            slow_window=params_dict.get("slow_window", 50),
        )
    elif strategy == "RSI Strategy":
        return compute_rsi_strategy(
            prices,
            rsi_period=params_dict.get("rsi_period", 14),
            oversold=params_dict.get("oversold", 30),
            overbought=params_dict.get("overbought", 70),
        )
    elif strategy == "Bollinger Bands":
        return compute_bollinger_bands(
            prices,
            window=params_dict.get("bb_window", 20),
            num_std=params_dict.get("bb_std", 2.0),
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def run_monte_carlo(
    portfolio_df: pd.DataFrame,
    initial_capital: float,
    n_simulations: int,
) -> dict | None:
    """
    Bootstrap daily portfolio returns to generate N simulated equity paths.

    Uses daily returns from the actual backtest equity curve as the resampling
    pool. This correctly captures cash periods between trades, not just
    round-trip trade P&L, giving a more accurate distribution of outcomes.

    Returns dict with keys: paths (np.ndarray shape n_sims x n_days+1),
    dates (list of labels for x-axis).
    """
    pv = portfolio_df["portfolio_value"]
    daily_returns = pv.pct_change().dropna().values
    n_periods = len(daily_returns)

    if n_periods < 5:
        return None

    rng = np.random.default_rng()
    sampled = rng.choice(daily_returns, size=(n_simulations, n_periods), replace=True)

    # Build equity paths: shape (n_simulations, n_periods+1)
    paths = np.empty((n_simulations, n_periods + 1))
    paths[:, 0] = initial_capital
    for t in range(n_periods):
        paths[:, t + 1] = paths[:, t] * (1 + sampled[:, t])

    return {"paths": paths, "n_periods": n_periods}


# ──────────────────────────────────────────────────────────────────────────────
# Chart builders
# ──────────────────────────────────────────────────────────────────────────────
def build_price_chart(strategy_df: pd.DataFrame, trade_log: pd.DataFrame, strategy: str) -> go.Figure:
    """Price chart with indicators and buy/sell markers."""
    df = strategy_df.copy()
    prices = df["price"]

    # Determine number of rows
    has_rsi = "rsi" in df.columns
    rows = 2 if has_rsi else 1
    row_heights = [0.7, 0.3] if has_rsi else [1.0]
    subplot_titles = ["Price", "RSI"] if has_rsi else ["Price"]

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        row_heights=row_heights,
        vertical_spacing=0.04,
        subplot_titles=subplot_titles,
    )

    # Candlestick / price line
    fig.add_trace(
        go.Scatter(
            x=prices.index,
            y=prices.values,
            name="Price",
            line=dict(color="#58a6ff", width=1.5),
            hovertemplate="%{x|%Y-%m-%d}<br>Price: $%{y:.2f}<extra></extra>",
        ),
        row=1, col=1,
    )

    # Strategy-specific overlays
    if strategy == "MA Crossover":
        if "fast_ma" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["fast_ma"], name="Fast MA",
                           line=dict(color="#f0883e", width=1.2, dash="dot"),
                           hovertemplate="%{x|%Y-%m-%d}<br>Fast MA: $%{y:.2f}<extra></extra>"),
                row=1, col=1,
            )
        if "slow_ma" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["slow_ma"], name="Slow MA",
                           line=dict(color="#bc8cff", width=1.2, dash="dot"),
                           hovertemplate="%{x|%Y-%m-%d}<br>Slow MA: $%{y:.2f}<extra></extra>"),
                row=1, col=1,
            )

    elif strategy == "Bollinger Bands":
        if "upper" in df.columns and "lower" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["upper"], name="Upper Band",
                           line=dict(color="#56d364", width=1, dash="dash"),
                           hovertemplate="%{x|%Y-%m-%d}<br>Upper: $%{y:.2f}<extra></extra>"),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=df["lower"], name="Lower Band",
                           line=dict(color="#f85149", width=1, dash="dash"),
                           fill="tonexty",
                           fillcolor="rgba(88,166,255,0.05)",
                           hovertemplate="%{x|%Y-%m-%d}<br>Lower: $%{y:.2f}<extra></extra>"),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=df["mid"], name="Middle Band",
                           line=dict(color="#e3b341", width=1, dash="dot"),
                           hovertemplate="%{x|%Y-%m-%d}<br>Mid: $%{y:.2f}<extra></extra>"),
                row=1, col=1,
            )

    elif strategy == "RSI Strategy":
        if "rsi" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["rsi"], name="RSI",
                           line=dict(color="#f0883e", width=1.5),
                           hovertemplate="%{x|%Y-%m-%d}<br>RSI: %{y:.1f}<extra></extra>"),
                row=2, col=1,
            )

    # Buy/sell markers from trade log
    if not trade_log.empty:
        buys = trade_log[trade_log["Action"] == "BUY"]
        sells_all = trade_log[trade_log["Action"].isin(["SELL", "SELL (SL)", "SELL (TP)"])]
        sells_normal = trade_log[trade_log["Action"] == "SELL"]
        sells_sl = trade_log[trade_log["Action"] == "SELL (SL)"]
        sells_tp = trade_log[trade_log["Action"] == "SELL (TP)"]

        if not buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=buys.index,
                    y=buys["Price"],
                    mode="markers",
                    name="Buy",
                    marker=dict(symbol="triangle-up", size=12, color="#56d364",
                                line=dict(color="#ffffff", width=0.5)),
                    hovertemplate="%{x|%Y-%m-%d}<br>BUY @ $%{y:.2f}<extra></extra>",
                ),
                row=1, col=1,
            )

        if not sells_normal.empty:
            fig.add_trace(
                go.Scatter(
                    x=sells_normal.index,
                    y=sells_normal["Price"],
                    mode="markers",
                    name="Sell",
                    marker=dict(symbol="triangle-down", size=12, color="#f85149",
                                line=dict(color="#ffffff", width=0.5)),
                    hovertemplate="%{x|%Y-%m-%d}<br>SELL @ $%{y:.2f}<extra></extra>",
                ),
                row=1, col=1,
            )

        if not sells_sl.empty:
            fig.add_trace(
                go.Scatter(
                    x=sells_sl.index,
                    y=sells_sl["Price"],
                    mode="markers",
                    name="Stop Loss",
                    marker=dict(symbol="triangle-down", size=12, color="#f0883e",
                                line=dict(color="#ffffff", width=0.5)),
                    hovertemplate="%{x|%Y-%m-%d}<br>SELL (SL) @ $%{y:.2f}<extra></extra>",
                ),
                row=1, col=1,
            )

        if not sells_tp.empty:
            fig.add_trace(
                go.Scatter(
                    x=sells_tp.index,
                    y=sells_tp["Price"],
                    mode="markers",
                    name="Take Profit",
                    marker=dict(symbol="triangle-down", size=12, color="#bc8cff",
                                line=dict(color="#ffffff", width=0.5)),
                    hovertemplate="%{x|%Y-%m-%d}<br>SELL (TP) @ $%{y:.2f}<extra></extra>",
                ),
                row=1, col=1,
            )

    # RSI reference lines
    if has_rsi:
        for level, color, label in [(70, "#f85149", "Overbought"), (30, "#56d364", "Oversold")]:
            fig.add_hline(y=level, line_dash="dash", line_color=color,
                          annotation_text=label, annotation_position="right",
                          row=2, col=1)
        fig.update_yaxes(range=[0, 100], row=2, col=1)

    _fig_layout(fig, "Price Chart with Signals")
    fig.update_layout(height=500 if has_rsi else 400)
    return fig


def build_equity_curve(
    portfolio_df: pd.DataFrame,
    initial_capital: float,
    benchmark_series: dict | None = None,
) -> go.Figure:
    """Equity curve: strategy vs. Buy & Hold, plus optional benchmarks."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=portfolio_df.index,
            y=portfolio_df["portfolio_value"],
            name="Strategy",
            line=dict(color="#58a6ff", width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>Strategy: $%{y:,.2f}<extra></extra>",
            fill="tozeroy",
            fillcolor="rgba(88,166,255,0.07)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=portfolio_df.index,
            y=portfolio_df["buy_hold_value"],
            name="Buy & Hold",
            line=dict(color="#e3b341", width=2, dash="dot"),
            hovertemplate="%{x|%Y-%m-%d}<br>Buy & Hold: $%{y:,.2f}<extra></extra>",
        )
    )

    # Benchmark overlays
    if benchmark_series:
        for bm_ticker, bm_values in benchmark_series.items():
            color = BENCHMARK_COLORS.get(bm_ticker, "#ffffff")
            fig.add_trace(
                go.Scatter(
                    x=bm_values.index,
                    y=bm_values.values,
                    name=bm_ticker,
                    line=dict(color=color, width=1.5, dash="dashdot"),
                    hovertemplate=f"%{{x|%Y-%m-%d}}<br>{bm_ticker}: $%{{y:,.2f}}<extra></extra>",
                )
            )

    # Initial capital reference line
    fig.add_hline(
        y=initial_capital,
        line_dash="dash",
        line_color="#484f58",
        annotation_text=f"Initial: ${initial_capital:,.0f}",
        annotation_position="bottom right",
    )

    _fig_layout(fig, "Equity Curve: Strategy vs. Buy & Hold")
    fig.update_layout(
        height=380,
        yaxis=dict(tickprefix="$", gridcolor="#21262d"),
    )
    return fig


def build_drawdown_chart(portfolio_df: pd.DataFrame) -> go.Figure:
    """Underwater / drawdown chart."""
    pv = portfolio_df["portfolio_value"]
    rolling_max = pv.cummax()
    drawdown = ((pv - rolling_max) / rolling_max) * 100

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown.values,
            name="Drawdown",
            line=dict(color="#f85149", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(248,81,73,0.15)",
            hovertemplate="%{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>",
        )
    )

    _fig_layout(fig, "Drawdown")
    fig.update_layout(
        height=250,
        yaxis=dict(ticksuffix="%", gridcolor="#21262d"),
    )
    return fig


def build_monte_carlo_fan_chart(paths: np.ndarray, initial_capital: float) -> go.Figure:
    """Fan chart: percentile bands of simulated equity paths over trading days."""
    n_steps = paths.shape[1]
    x = list(range(n_steps))

    p5  = np.percentile(paths,  5, axis=0)
    p25 = np.percentile(paths, 25, axis=0)
    p50 = np.percentile(paths, 50, axis=0)
    p75 = np.percentile(paths, 75, axis=0)
    p95 = np.percentile(paths, 95, axis=0)

    fig = go.Figure()

    # 5th–95th outer band
    fig.add_trace(go.Scatter(
        x=x, y=p95,
        line=dict(color="rgba(88,166,255,0)"),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=p5,
        fill="tonexty", fillcolor="rgba(88,166,255,0.10)",
        line=dict(color="rgba(88,166,255,0)"),
        name="5th – 95th percentile",
        hoverinfo="skip",
    ))

    # 25th–75th inner band
    fig.add_trace(go.Scatter(
        x=x, y=p75,
        line=dict(color="rgba(88,166,255,0)"),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=p25,
        fill="tonexty", fillcolor="rgba(88,166,255,0.22)",
        line=dict(color="rgba(88,166,255,0)"),
        name="25th – 75th percentile",
        hoverinfo="skip",
    ))

    # Boundary lines (visible edges)
    for y_vals, label, color, dash in [
        (p95, "95th Pct", "#56d364", "dot"),
        (p5,  "5th Pct",  "#f85149", "dot"),
    ]:
        fig.add_trace(go.Scatter(
            x=x, y=y_vals,
            line=dict(color=color, width=1, dash=dash),
            name=label,
            hovertemplate=f"Day %{{x}}<br>{label}: $%{{y:,.0f}}<extra></extra>",
        ))

    # Median
    fig.add_trace(go.Scatter(
        x=x, y=p50,
        line=dict(color="#58a6ff", width=2.5),
        name="Median",
        hovertemplate="Day %{x}<br>Median: $%{y:,.0f}<extra></extra>",
    ))

    fig.add_hline(
        y=initial_capital,
        line_dash="dash", line_color="#484f58",
        annotation_text=f"Initial: ${initial_capital:,.0f}",
        annotation_position="bottom right",
    )

    _fig_layout(fig, "Simulated Equity Paths")
    fig.update_layout(
        height=420,
        xaxis=dict(title="Trading Day"),
        yaxis=dict(tickprefix="$", gridcolor="#21262d"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_monte_carlo_histogram(paths: np.ndarray, initial_capital: float) -> go.Figure:
    """Histogram of final portfolio values with profit/loss split coloring."""
    final_values = paths[:, -1]
    mean_val   = float(np.mean(final_values))
    median_val = float(np.median(final_values))
    p5_val     = float(np.percentile(final_values, 5))
    p95_val    = float(np.percentile(final_values, 95))

    profit_vals = final_values[final_values >= initial_capital]
    loss_vals   = final_values[final_values <  initial_capital]

    fig = go.Figure()

    if len(loss_vals):
        fig.add_trace(go.Histogram(
            x=loss_vals, nbinsx=40,
            marker_color="rgba(248,81,73,0.55)",
            marker_line=dict(color="rgba(248,81,73,0.8)", width=0.5),
            name="Loss", hovertemplate="$%{x:,.0f}<br>Count: %{y}<extra></extra>",
        ))
    if len(profit_vals):
        fig.add_trace(go.Histogram(
            x=profit_vals, nbinsx=40,
            marker_color="rgba(86,211,100,0.55)",
            marker_line=dict(color="rgba(86,211,100,0.8)", width=0.5),
            name="Profit", hovertemplate="$%{x:,.0f}<br>Count: %{y}<extra></extra>",
        ))

    for x_val, label, color, dash in [
        (mean_val,        f"Mean ${mean_val:,.0f}",          "#e3b341", "dash"),
        (median_val,      f"Median ${median_val:,.0f}",       "#58a6ff", "dot"),
        (p5_val,          f"5th Pct ${p5_val:,.0f}",          "#f85149", "dash"),
        (p95_val,         f"95th Pct ${p95_val:,.0f}",        "#56d364", "dash"),
        (initial_capital, f"Initial ${initial_capital:,.0f}", "#484f58", "dash"),
    ]:
        fig.add_vline(x=x_val, line_dash=dash, line_color=color,
                      annotation_text=label, annotation_position="top right")

    _fig_layout(fig, "Final Portfolio Value Distribution")
    fig.update_layout(
        height=380,
        barmode="overlay",
        xaxis=dict(title="Final Portfolio Value", tickprefix="$"),
        yaxis=dict(title="Simulations"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Walk-Forward helpers
# ──────────────────────────────────────────────────────────────────────────────
def _wf_param_grid(strategy: str) -> list:
    """Return a fixed small parameter grid for walk-forward optimization."""
    if strategy == "MA Crossover":
        combos = []
        for fast in [5, 10, 15, 20, 25, 30]:
            for slow in [20, 40, 60, 80, 100, 150]:
                if fast < slow:
                    combos.append({"fast_window": fast, "slow_window": slow})
        return combos
    elif strategy == "RSI Strategy":
        combos = []
        for period in [7, 10, 14, 20, 25]:
            for oversold in [20, 25, 30, 35, 40]:
                combos.append({"rsi_period": period, "oversold": oversold, "overbought": 70})
        return combos
    elif strategy == "Bollinger Bands":
        combos = []
        for window in [10, 15, 20, 25, 30]:
            for std in [1.5, 2.0, 2.5, 3.0]:
                combos.append({"bb_window": window, "bb_std": std})
        return combos
    return []


def _format_params(strategy: str, params: dict) -> str:
    """Format params dict into a human-readable string."""
    if strategy == "MA Crossover":
        return f"Fast MA: {params['fast_window']}, Slow MA: {params['slow_window']}"
    elif strategy == "RSI Strategy":
        return f"RSI Period: {params['rsi_period']}, Oversold: {params['oversold']}"
    elif strategy == "Bollinger Bands":
        return f"BB Window: {params['bb_window']}, Std Dev: {params['bb_std']}"
    return str(params)


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    # Ticker
    ticker = st.text_input("Ticker Symbol", value="AAPL").upper().strip()

    # Date range
    col_s, col_e = st.columns(2)
    with col_s:
        start_date = st.date_input(
            "Start Date",
            value=datetime.date(2020, 1, 1),
            min_value=datetime.date(2000, 1, 1),
        )
    with col_e:
        end_date = st.date_input(
            "End Date",
            value=datetime.date.today(),
            min_value=datetime.date(2000, 1, 2),
        )

    st.markdown("---")

    # Strategy selector
    strategy = st.selectbox(
        "Strategy",
        options=["MA Crossover", "RSI Strategy", "Bollinger Bands"],
        index=0,
    )

    st.markdown("#### Strategy Parameters")

    params_dict: dict = {}

    if strategy == "MA Crossover":
        fast_window = st.slider("Fast MA Window", min_value=2, max_value=100, value=10, step=1)
        slow_window = st.slider("Slow MA Window", min_value=5, max_value=300, value=50, step=5)
        if fast_window >= slow_window:
            st.warning("Fast window should be smaller than slow window.")
        params_dict = {"fast_window": fast_window, "slow_window": slow_window}

    elif strategy == "RSI Strategy":
        rsi_period = st.slider("RSI Period", min_value=2, max_value=50, value=14, step=1)
        oversold = st.slider("Oversold Threshold", min_value=5, max_value=49, value=30, step=1)
        overbought = st.slider("Overbought Threshold", min_value=51, max_value=95, value=70, step=1)
        params_dict = {"rsi_period": rsi_period, "oversold": oversold, "overbought": overbought}

    elif strategy == "Bollinger Bands":
        bb_window = st.slider("BB Window", min_value=5, max_value=100, value=20, step=1)
        bb_std = st.slider("Std Dev Multiplier", min_value=0.5, max_value=4.0, value=2.0, step=0.1)
        params_dict = {"bb_window": bb_window, "bb_std": bb_std}

    st.markdown("---")

    # Risk Management
    st.markdown("#### Risk Management")
    sl_enabled = st.checkbox("Enable Stop Loss", value=False)
    if sl_enabled:
        stop_loss_pct = st.slider("Stop Loss %", 1.0, 30.0, 5.0, 0.5)
    else:
        stop_loss_pct = 0.0

    tp_enabled = st.checkbox("Enable Take Profit", value=False)
    if tp_enabled:
        take_profit_pct = st.slider("Take Profit %", 1.0, 50.0, 10.0, 0.5)
    else:
        take_profit_pct = 0.0

    st.markdown("---")

    initial_capital = st.number_input(
        "Initial Capital ($)",
        min_value=100.0,
        max_value=10_000_000.0,
        value=10_000.0,
        step=1000.0,
        format="%.0f",
    )

    # Benchmarks multiselect
    selected_benchmarks = st.multiselect(
        "Benchmarks",
        options=["SPY", "QQQ", "DIA", "IWM"],
        default=["SPY"],
    )

    st.markdown("---")
    run_btn = st.button("▶ Run Backtest", use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
# Current sidebar params snapshot
# ──────────────────────────────────────────────────────────────────────────────
current_sidebar_params = {
    "ticker": ticker,
    "start_date": str(start_date),
    "end_date": str(end_date),
    "strategy": strategy,
    "params_dict": params_dict,
    "initial_capital": initial_capital,
    "benchmarks": selected_benchmarks,
    "stop_loss_pct": stop_loss_pct,
    "take_profit_pct": take_profit_pct,
}

# ──────────────────────────────────────────────────────────────────────────────
# Main panel header
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("# 📈 Backtesting Dashboard")
st.markdown(
    "Configure your strategy in the sidebar and click **Run Backtest** to see results."
)

# ──────────────────────────────────────────────────────────────────────────────
# Run button handler — compute and store in session state
# ──────────────────────────────────────────────────────────────────────────────
if run_btn:
    # Validate
    if start_date >= end_date:
        st.error("Start date must be before end date.")
        st.stop()
    if not ticker:
        st.error("Please enter a valid ticker symbol.")
        st.stop()

    with st.spinner(f"Fetching data for **{ticker}**..."):
        raw_df = fetch_data(ticker, str(start_date), str(end_date))

    if raw_df.empty:
        st.error(
            f"No data returned for **{ticker}** in the selected date range. "
            "Check the ticker symbol and try again."
        )
        st.stop()

    if len(raw_df) < 60:
        st.warning(
            f"Only {len(raw_df)} trading days found. Some indicators may not compute correctly. "
            "Consider widening the date range."
        )

    prices = raw_df["Close"].squeeze()

    with st.spinner("Computing strategy signals..."):
        try:
            strategy_df = compute_strategy(strategy, prices, params_dict)
        except Exception as exc:
            st.error(f"Strategy computation failed: {exc}")
            st.stop()

    if strategy_df.empty:
        st.error("Strategy produced no data. Try a longer date range or smaller indicator windows.")
        st.stop()

    with st.spinner("Running backtest..."):
        portfolio_df, trade_log = run_backtest(
            strategy_df,
            initial_capital=initial_capital,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
        )

    m = compute_metrics(portfolio_df, trade_log, initial_capital)

    # Fetch benchmark data and normalise to initial_capital
    benchmark_series = {}
    for bm in selected_benchmarks:
        bm_df = fetch_data(bm, str(start_date), str(end_date))
        if not bm_df.empty:
            bm_prices = bm_df["Close"].squeeze()
            # Align to portfolio index
            bm_prices = bm_prices.reindex(portfolio_df.index, method="ffill")
            first_valid = bm_prices.dropna().iloc[0] if not bm_prices.dropna().empty else None
            if first_valid and first_valid != 0:
                benchmark_series[bm] = (bm_prices / first_valid) * initial_capital

    st.session_state.tab1_results = {
        "strategy_df": strategy_df,
        "portfolio_df": portfolio_df,
        "trade_log": trade_log,
        "metrics": m,
        "initial_capital": initial_capital,
        "ticker": ticker,
        "strategy": strategy,
        "benchmark_series": benchmark_series,
        "selected_benchmarks": selected_benchmarks,
        "stop_loss_pct": stop_loss_pct,
        "take_profit_pct": take_profit_pct,
    }
    st.session_state.run_params = current_sidebar_params
    # Clear Monte Carlo results when a new backtest is run
    st.session_state.monte_carlo_results = None

# ──────────────────────────────────────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Single Backtest",
    "🔀 Multi-Ticker",
    "🔧 Optimize",
    "🔬 Walk-Forward",
    "💼 Portfolio",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single Backtest
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if st.session_state.tab1_results is None:
        st.info("👈 Set your parameters in the sidebar and press **Run Backtest** to begin.")
    else:
        res = st.session_state.tab1_results

        # Warn if sidebar params changed since last run
        if st.session_state.run_params != current_sidebar_params:
            st.warning("Sidebar parameters have changed. Press **Run Backtest** to update results.")

        m = res["metrics"]
        portfolio_df = res["portfolio_df"]
        strategy_df = res["strategy_df"]
        trade_log = res["trade_log"]
        cap = res["initial_capital"]
        strat = res["strategy"]
        benchmark_series = res["benchmark_series"]
        selected_bms = res["selected_benchmarks"]

        # ── Metrics cards ──────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-header">Performance Metrics</div>', unsafe_allow_html=True)

        col1, col2, col3, col4, col5, col6 = st.columns(6)

        with col1:
            st.metric(
                "Total Return",
                f"{m['total_return_pct']:+.2f}%",
                delta=f"B&H: {m['buy_hold_return_pct']:+.2f}%",
                delta_color="off",
            )
        with col2:
            st.metric("Annualized Return", f"{m['annualized_return_pct']:+.2f}%")
        with col3:
            st.metric("Sharpe Ratio", f"{m['sharpe_ratio']:.3f}")
        with col4:
            st.metric("Max Drawdown", f"{m['max_drawdown_pct']:.2f}%")
        with col5:
            st.metric("Win Rate", f"{m['win_rate_pct']:.1f}%")
        with col6:
            st.metric("# Trades", str(m["num_trades"]))

        # Final value callout with benchmark returns
        bm_parts = ""
        for bm, bm_vals in benchmark_series.items():
            if not bm_vals.empty:
                bm_ret = (bm_vals.iloc[-1] - cap) / cap * 100
                bm_parts += f"&nbsp;|&nbsp; <b>{bm}:</b> {bm_ret:+.2f}%"

        st.markdown(
            f"<p style='font-size:16px'>"
            f"<b>Final Portfolio Value:</b> ${m['final_value']:,.2f} &nbsp;|&nbsp; "
            f"<b>Initial Capital:</b> ${cap:,.2f} &nbsp;|&nbsp; "
            f"<b>Buy &amp; Hold Return:</b> {m['buy_hold_return_pct']:+.2f}%"
            f"{bm_parts}"
            f"</p>",
            unsafe_allow_html=True,
        )

        # ── Charts ─────────────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-header">Price Chart</div>', unsafe_allow_html=True)
        price_fig = build_price_chart(strategy_df, trade_log, strat)
        st.plotly_chart(price_fig, use_container_width=True)

        st.markdown('<div class="section-header">Equity Curve</div>', unsafe_allow_html=True)
        equity_fig = build_equity_curve(portfolio_df, cap, benchmark_series=benchmark_series)
        st.plotly_chart(equity_fig, use_container_width=True)

        st.markdown('<div class="section-header">Drawdown</div>', unsafe_allow_html=True)
        dd_fig = build_drawdown_chart(portfolio_df)
        st.plotly_chart(dd_fig, use_container_width=True)

        # ── Trade log ──────────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-header">Trade Log</div>', unsafe_allow_html=True)

        if trade_log.empty:
            st.info("No trades were executed during this period. Consider adjusting strategy parameters or widening the date range.")
        else:
            display_log = trade_log.copy()
            display_log.index = display_log.index.strftime("%Y-%m-%d")
            display_log["Price"] = display_log["Price"].map("${:.4f}".format)
            display_log["Shares"] = display_log["Shares"].map("{:.4f}".format)
            display_log["Portfolio Value"] = display_log["Portfolio Value"].map("${:,.2f}".format)

            def highlight_action(val):
                if val == "BUY":
                    return "color: #56d364; font-weight: bold;"
                elif val == "SELL (SL)":
                    return "color: #f0883e; font-weight: bold;"
                elif val == "SELL (TP)":
                    return "color: #bc8cff; font-weight: bold;"
                else:
                    return "color: #f85149; font-weight: bold;"

            styled = display_log.style.applymap(highlight_action, subset=["Action"])
            st.dataframe(styled, use_container_width=True, height=min(400, 40 + len(display_log) * 38))

        # ── CSV Export ─────────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-header">Export Results</div>', unsafe_allow_html=True)

        export_col1, export_col2 = st.columns(2)

        with export_col1:
            if not trade_log.empty:
                trade_log_csv = trade_log.reset_index().to_csv(index=False)
                st.download_button(
                    label="⬇ Download Trade Log (CSV)",
                    data=trade_log_csv,
                    file_name=f"{res['ticker']}_trade_log.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.button("⬇ Download Trade Log (CSV)", disabled=True, use_container_width=True)

        with export_col2:
            equity_export = portfolio_df[["portfolio_value", "buy_hold_value"]].copy()
            equity_export.index.name = "date"
            equity_export_csv = equity_export.reset_index().to_csv(index=False)
            st.download_button(
                label="⬇ Download Equity Curve (CSV)",
                data=equity_export_csv,
                file_name=f"{res['ticker']}_equity_curve.csv",
                mime="text/csv",
                use_container_width=True,
            )

        # ── Monte Carlo Simulation ─────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-header">🎲 Monte Carlo Simulation</div>', unsafe_allow_html=True)
        st.markdown(
            "Bootstraps the strategy's daily returns to simulate thousands of alternative "
            "equity paths over the same time horizon. Shows the range of outcomes your "
            "strategy could have produced under different ordering of the same return days."
        )

        mc_col_a, mc_col_b = st.columns([2, 1])
        with mc_col_a:
            mc_n_sims = st.slider("Number of simulations", 100, 2000, 1000, 100, key="mc_n_sims")
        with mc_col_b:
            st.markdown("<br>", unsafe_allow_html=True)
            run_mc = st.button("▶ Run Monte Carlo", key="run_mc_btn", use_container_width=True)

        if run_mc:
            with st.spinner("Running simulations..."):
                mc_result = run_monte_carlo(portfolio_df, cap, mc_n_sims)
            if mc_result is None:
                st.warning("Not enough trading days to run a simulation. Widen the date range.")
                st.session_state.monte_carlo_results = None
            else:
                st.session_state.monte_carlo_results = {
                    "paths": mc_result["paths"],
                    "initial_capital": cap,
                    "n_sims": mc_n_sims,
                    "n_periods": mc_result["n_periods"],
                }

        if st.session_state.monte_carlo_results is not None:
            mc_data  = st.session_state.monte_carlo_results
            mc_paths = mc_data["paths"]
            mc_cap   = mc_data["initial_capital"]
            mc_n     = mc_data["n_sims"]
            mc_days  = mc_data["n_periods"]

            final_vals   = mc_paths[:, -1]
            median_final = float(np.median(final_vals))
            mean_final   = float(np.mean(final_vals))
            prob_profit  = float((final_vals > mc_cap).mean() * 100)
            p5_final     = float(np.percentile(final_vals, 5))
            p95_final    = float(np.percentile(final_vals, 95))
            best_case    = float(np.max(final_vals))
            worst_case   = float(np.min(final_vals))

            st.markdown(
                f"<p style='color:#8b949e; font-size:13px;'>"
                f"{mc_n:,} simulations &nbsp;·&nbsp; {mc_days:,} trading days each &nbsp;·&nbsp; "
                f"bootstrapped from actual daily returns</p>",
                unsafe_allow_html=True,
            )

            # Metric cards — two rows
            mc_c1, mc_c2, mc_c3, mc_c4 = st.columns(4)
            with mc_c1:
                delta_median = f"{(median_final - mc_cap) / mc_cap * 100:+.1f}% vs initial"
                st.metric("Median Outcome", f"${median_final:,.0f}", delta=delta_median,
                          delta_color="normal" if median_final >= mc_cap else "inverse")
            with mc_c2:
                st.metric("Probability of Profit", f"{prob_profit:.1f}%")
            with mc_c3:
                st.metric("5th Percentile (VaR)", f"${p5_final:,.0f}",
                          delta=f"{(p5_final - mc_cap) / mc_cap * 100:+.1f}% vs initial",
                          delta_color="inverse" if p5_final < mc_cap else "normal")
            with mc_c4:
                st.metric("95th Percentile (Upside)", f"${p95_final:,.0f}",
                          delta=f"{(p95_final - mc_cap) / mc_cap * 100:+.1f}% vs initial",
                          delta_color="normal")

            mc_c5, mc_c6 = st.columns(2)
            with mc_c5:
                st.metric("Mean Outcome", f"${mean_final:,.0f}",
                          delta=f"{(mean_final - mc_cap) / mc_cap * 100:+.1f}% vs initial",
                          delta_color="normal" if mean_final >= mc_cap else "inverse")
            with mc_c6:
                st.metric("Interquartile Range",
                          f"${float(np.percentile(final_vals,25)):,.0f} – ${float(np.percentile(final_vals,75)):,.0f}")

            # Fan chart full width
            st.plotly_chart(build_monte_carlo_fan_chart(mc_paths, mc_cap), use_container_width=True)

            # Histogram full width
            st.plotly_chart(build_monte_carlo_histogram(mc_paths, mc_cap), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Multi-Ticker Comparison
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 🔀 Multi-Ticker Comparison")
    st.markdown(
        "Compare the selected strategy across multiple tickers using the same parameters "
        "and date range configured in the sidebar."
    )

    multi_tickers_input = st.text_input(
        "Tickers (comma-separated)",
        value="AAPL, MSFT, GOOGL, NVDA",
        key="multi_tickers_input",
    )

    run_multi_btn = st.button("▶ Run Comparison", key="run_multi_btn", use_container_width=True)

    if run_multi_btn:
        tickers_list = [t.strip().upper() for t in multi_tickers_input.split(",") if t.strip()]

        if not tickers_list:
            st.error("Please enter at least one ticker.")
        elif start_date >= end_date:
            st.error("Start date must be before end date.")
        else:
            multi_results = []
            norm_curves = {}

            n_tickers_multi = len(tickers_list)
            _pb = st.progress(0.0, text=f"Processing {tickers_list[0]}... (1/{n_tickers_multi})")

            for idx, tk in enumerate(tickers_list):
                _pb.progress((idx + 1) / n_tickers_multi, text=f"Processing {tk}... ({idx + 1}/{n_tickers_multi})")
                try:
                    df_tk = fetch_data(tk, str(start_date), str(end_date))
                    if df_tk.empty:
                        st.warning(f"No data for {tk}, skipping.")
                        continue

                    prices_tk = df_tk["Close"].squeeze()
                    strat_df_tk = compute_strategy(strategy, prices_tk, params_dict)

                    if strat_df_tk.empty:
                        st.warning(f"No signals for {tk}, skipping.")
                        continue

                    port_df_tk, tlog_tk = run_backtest(strat_df_tk, initial_capital=initial_capital)
                    m_tk = compute_metrics(port_df_tk, tlog_tk, initial_capital)

                    multi_results.append({
                        "Ticker": tk,
                        "Total Return %": m_tk["total_return_pct"],
                        "Ann. Return %": m_tk["annualized_return_pct"],
                        "Sharpe": m_tk["sharpe_ratio"],
                        "Max Drawdown %": m_tk["max_drawdown_pct"],
                        "Win Rate %": m_tk["win_rate_pct"],
                        "# Trades": m_tk["num_trades"],
                    })

                    pv = port_df_tk["portfolio_value"]
                    norm_curves[tk] = (pv / pv.iloc[0]) * 100

                except Exception as exc:
                    st.warning(f"Error processing {tk}: {exc}")

            _pb.empty()

            st.session_state.tab2_results = {
                "multi_results": multi_results,
                "norm_curves": norm_curves,
            }

    # Display results
    if st.session_state.tab2_results is not None:
        t2 = st.session_state.tab2_results
        norm_curves = t2["norm_curves"]
        multi_results = t2["multi_results"]

        if norm_curves:
            st.markdown("---")
            st.markdown('<div class="section-header">Normalized Equity Curves (base = 100)</div>', unsafe_allow_html=True)

            MULTI_COLORS = [
                "#58a6ff", "#f0883e", "#56d364", "#bc8cff",
                "#e3b341", "#f85149", "#79c0ff", "#ffa657",
            ]

            norm_fig = go.Figure()
            for i, (tk, curve) in enumerate(norm_curves.items()):
                color = MULTI_COLORS[i % len(MULTI_COLORS)]
                norm_fig.add_trace(
                    go.Scatter(
                        x=curve.index,
                        y=curve.values,
                        name=tk,
                        line=dict(color=color, width=2),
                        hovertemplate=f"%{{x|%Y-%m-%d}}<br>{tk}: %{{y:.2f}}<extra></extra>",
                    )
                )

            norm_fig.add_hline(
                y=100,
                line_dash="dash",
                line_color="#484f58",
                annotation_text="Start = 100",
                annotation_position="bottom right",
            )

            _fig_layout(norm_fig, "Normalized Strategy Equity Curves")
            norm_fig.update_layout(height=420)
            st.plotly_chart(norm_fig, use_container_width=True)

        if multi_results:
            st.markdown("---")
            st.markdown('<div class="section-header">Comparison Metrics</div>', unsafe_allow_html=True)

            metrics_df = pd.DataFrame(multi_results)

            def style_total_return(val):
                color = "#56d364" if val >= 0 else "#f85149"
                return f"color: {color}; font-weight: bold;"

            styled_metrics = (
                metrics_df.style
                .applymap(style_total_return, subset=["Total Return %"])
                .format({
                    "Total Return %": "{:+.2f}%",
                    "Ann. Return %": "{:+.2f}%",
                    "Sharpe": "{:.3f}",
                    "Max Drawdown %": "{:.2f}%",
                    "Win Rate %": "{:.1f}%",
                    "# Trades": "{:d}",
                })
            )
            st.dataframe(styled_metrics, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Parameter Optimization
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## 🔧 Parameter Optimization")
    st.markdown(
        "Sweep parameter ranges for the selected strategy and find the combination "
        "with the best total return. The grid is capped at ~100 combinations."
    )

    if start_date >= end_date:
        st.error("Start date must be before end date.")
    else:
        # ── Per-strategy sweep controls ────────────────────────────────────────
        st.markdown("### Sweep Range")

        if strategy == "MA Crossover":
            st.markdown("**Fast MA Window**")
            c1, c2, c3 = st.columns(3)
            with c1:
                fast_min = st.number_input("Min", value=5, min_value=2, max_value=98, key="opt_fast_min")
            with c2:
                fast_max = st.number_input("Max", value=30, min_value=3, max_value=100, key="opt_fast_max")
            with c3:
                fast_step = st.number_input("Step", value=5, min_value=1, max_value=20, key="opt_fast_step")

            st.markdown("**Slow MA Window**")
            c4, c5, c6 = st.columns(3)
            with c4:
                slow_min = st.number_input("Min", value=20, min_value=5, max_value=298, key="opt_slow_min")
            with c5:
                slow_max = st.number_input("Max", value=100, min_value=6, max_value=300, key="opt_slow_max")
            with c6:
                slow_step = st.number_input("Step", value=10, min_value=1, max_value=50, key="opt_slow_step")

            param1_label = "Fast MA Window"
            param2_label = "Slow MA Window"

        elif strategy == "RSI Strategy":
            st.markdown("**RSI Period**")
            c1, c2, c3 = st.columns(3)
            with c1:
                rsi_p_min = st.number_input("Min", value=5, min_value=2, max_value=48, key="opt_rsi_p_min")
            with c2:
                rsi_p_max = st.number_input("Max", value=25, min_value=3, max_value=50, key="opt_rsi_p_max")
            with c3:
                rsi_p_step = st.number_input("Step", value=2, min_value=1, max_value=10, key="opt_rsi_p_step")

            st.markdown("**Oversold Threshold**")
            c4, c5, c6 = st.columns(3)
            with c4:
                os_min = st.number_input("Min", value=20, min_value=5, max_value=45, key="opt_os_min")
            with c5:
                os_max = st.number_input("Max", value=40, min_value=6, max_value=49, key="opt_os_max")
            with c6:
                os_step = st.number_input("Step", value=5, min_value=1, max_value=10, key="opt_os_step")

            param1_label = "RSI Period"
            param2_label = "Oversold Threshold"

        elif strategy == "Bollinger Bands":
            st.markdown("**BB Window**")
            c1, c2, c3 = st.columns(3)
            with c1:
                bb_w_min = st.number_input("Min", value=10, min_value=5, max_value=98, key="opt_bb_w_min")
            with c2:
                bb_w_max = st.number_input("Max", value=40, min_value=6, max_value=100, key="opt_bb_w_max")
            with c3:
                bb_w_step = st.number_input("Step", value=5, min_value=1, max_value=20, key="opt_bb_w_step")

            st.markdown("**Std Dev Multiplier**")
            c4, c5, c6 = st.columns(3)
            with c4:
                bb_s_min = st.number_input("Min", value=1.0, min_value=0.5, max_value=3.5, step=0.5, key="opt_bb_s_min")
            with c5:
                bb_s_max = st.number_input("Max", value=3.0, min_value=1.0, max_value=4.0, step=0.5, key="opt_bb_s_max")
            with c6:
                bb_s_step = st.number_input("Step", value=0.5, min_value=0.1, max_value=1.0, step=0.1, key="opt_bb_s_step")

            param1_label = "BB Window"
            param2_label = "Std Dev Multiplier"

        run_opt_btn = st.button("▶ Run Optimization", key="run_opt_btn", use_container_width=True)

        if run_opt_btn:
            if not ticker:
                st.error("Please enter a valid ticker symbol in the sidebar.")
            else:
                with st.spinner(f"Fetching data for **{ticker}**..."):
                    raw_df_opt = fetch_data(ticker, str(start_date), str(end_date))

                if raw_df_opt.empty:
                    st.error(f"No data returned for **{ticker}**.")
                else:
                    prices_opt = raw_df_opt["Close"].squeeze()

                    # Build parameter grids
                    if strategy == "MA Crossover":
                        p1_vals = list(range(int(fast_min), int(fast_max) + 1, int(fast_step)))
                        p2_vals = list(range(int(slow_min), int(slow_max) + 1, int(slow_step)))
                    elif strategy == "RSI Strategy":
                        p1_vals = list(range(int(rsi_p_min), int(rsi_p_max) + 1, int(rsi_p_step)))
                        p2_vals = list(range(int(os_min), int(os_max) + 1, int(os_step)))
                    elif strategy == "Bollinger Bands":
                        p1_vals = list(range(int(bb_w_min), int(bb_w_max) + 1, int(bb_w_step)))
                        raw_std_vals = []
                        v = bb_s_min
                        while v <= bb_s_max + 1e-9:
                            raw_std_vals.append(round(v, 2))
                            v += bb_s_step
                        p2_vals = raw_std_vals

                    # Ensure non-empty
                    if not p1_vals:
                        p1_vals = [int(fast_min) if strategy == "MA Crossover" else (int(rsi_p_min) if strategy == "RSI Strategy" else int(bb_w_min))]
                    if not p2_vals:
                        p2_vals = [int(slow_min) if strategy == "MA Crossover" else (int(os_min) if strategy == "RSI Strategy" else round(float(bb_s_min), 2))]

                    # Cap grid to ~100 combinations
                    MAX_COMBOS = 100
                    all_combos = list(itertools.product(p1_vals, p2_vals))
                    if len(all_combos) > MAX_COMBOS:
                        step_factor = int(np.ceil(len(all_combos) / MAX_COMBOS))
                        all_combos = all_combos[::step_factor]

                    total_combos = len(all_combos)
                    results_grid = {}
                    combo_records = []
                    _pb = st.progress(0.0, text=f"Optimizing... 0/{total_combos}")

                    for i, (p1, p2) in enumerate(all_combos):
                        _pb.progress((i + 1) / total_combos, text=f"Optimizing... {i + 1}/{total_combos} — {param1_label}={p1}, {param2_label}={p2}")
                        try:
                            if strategy == "MA Crossover":
                                if p1 >= p2:
                                    results_grid[(p1, p2)] = np.nan
                                    continue
                                opt_params = {"fast_window": int(p1), "slow_window": int(p2)}
                            elif strategy == "RSI Strategy":
                                opt_params = {"rsi_period": int(p1), "oversold": int(p2), "overbought": 70}
                            elif strategy == "Bollinger Bands":
                                opt_params = {"bb_window": int(p1), "bb_std": float(p2)}

                            s_df = compute_strategy(strategy, prices_opt, opt_params)
                            if s_df.empty:
                                results_grid[(p1, p2)] = np.nan
                                continue

                            p_df, t_log = run_backtest(s_df, initial_capital=initial_capital)
                            m_opt = compute_metrics(p_df, t_log, initial_capital)
                            ret = m_opt["total_return_pct"]
                            results_grid[(p1, p2)] = ret

                            combo_records.append({
                                param1_label: p1,
                                param2_label: p2,
                                "Total Return %": ret,
                                "Sharpe": m_opt["sharpe_ratio"],
                                "# Trades": m_opt["num_trades"],
                            })
                        except Exception:
                            results_grid[(p1, p2)] = np.nan

                    _pb.empty()

                    st.session_state.tab3_results = {
                        "results_grid": results_grid,
                        "combo_records": combo_records,
                        "p1_vals": sorted(set(c[0] for c in all_combos)),
                        "p2_vals": sorted(set(c[1] for c in all_combos)),
                        "param1_label": param1_label,
                        "param2_label": param2_label,
                    }

        # Display optimization results
        if st.session_state.tab3_results is not None:
            t3 = st.session_state.tab3_results
            results_grid = t3["results_grid"]
            combo_records = t3["combo_records"]
            p1_unique = t3["p1_vals"]
            p2_unique = t3["p2_vals"]
            p1_lbl = t3["param1_label"]
            p2_lbl = t3["param2_label"]

            if results_grid:
                st.markdown("---")
                st.markdown('<div class="section-header">Return Heatmap</div>', unsafe_allow_html=True)

                # Build z matrix: rows = p2, cols = p1
                z_matrix = []
                for p2v in p2_unique:
                    row_vals = []
                    for p1v in p1_unique:
                        row_vals.append(results_grid.get((p1v, p2v), np.nan))
                    z_matrix.append(row_vals)

                heatmap_fig = go.Figure(
                    data=go.Heatmap(
                        z=z_matrix,
                        x=[str(v) for v in p1_unique],
                        y=[str(v) for v in p2_unique],
                        colorscale="RdYlGn",
                        colorbar=dict(title="Return %"),
                        hovertemplate=(
                            f"{p1_lbl}: %{{x}}<br>"
                            f"{p2_lbl}: %{{y}}<br>"
                            "Return: %{z:.2f}%<extra></extra>"
                        ),
                    )
                )

                _fig_layout(heatmap_fig, f"Total Return % Heatmap: {p1_lbl} vs {p2_lbl}")
                heatmap_fig.update_layout(
                    height=450,
                    xaxis=dict(title=p1_lbl),
                    yaxis=dict(title=p2_lbl),
                )
                st.plotly_chart(heatmap_fig, use_container_width=True)

            if combo_records:
                st.markdown("---")
                st.markdown('<div class="section-header">Top 5 Parameter Combinations</div>', unsafe_allow_html=True)

                top5_df = (
                    pd.DataFrame(combo_records)
                    .sort_values("Total Return %", ascending=False)
                    .head(5)
                    .reset_index(drop=True)
                )

                def style_opt_return(val):
                    color = "#56d364" if val >= 0 else "#f85149"
                    return f"color: {color}; font-weight: bold;"

                styled_top5 = (
                    top5_df.style
                    .applymap(style_opt_return, subset=["Total Return %"])
                    .format({
                        "Total Return %": "{:+.2f}%",
                        "Sharpe": "{:.3f}",
                        "# Trades": "{:d}",
                    })
                )
                st.dataframe(styled_top5, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Walk-Forward Testing
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## 🔬 Walk-Forward Testing")
    st.markdown(
        "Optimize parameters on in-sample data, then validate on unseen out-of-sample data "
        "to detect overfitting."
    )

    if start_date >= end_date:
        st.error("Start date must be before end date.")
    else:
        split_pct = st.slider(
            "In-Sample Split %", 50, 85, 70, 5,
            help="Percentage of data used for optimization. Remainder is out-of-sample.",
            key="wf_split_pct",
        )

        run_wf_btn = st.button("▶ Run Walk-Forward", key="run_wf_btn", use_container_width=True)

        if run_wf_btn:
            if not ticker:
                st.error("Please enter a valid ticker symbol in the sidebar.")
            else:
                with st.spinner(f"Fetching data for **{ticker}**..."):
                    try:
                        raw_df_wf = fetch_data(ticker, str(start_date), str(end_date))
                    except Exception as exc:
                        st.error(f"Data fetch failed: {exc}")
                        raw_df_wf = pd.DataFrame()

                if raw_df_wf.empty:
                    st.error(f"No data returned for **{ticker}**.")
                else:
                    prices_wf = raw_df_wf["Close"].squeeze()
                    n_total = len(prices_wf)
                    split_idx = int(n_total * split_pct / 100)

                    if split_idx < 30 or (n_total - split_idx) < 20:
                        st.error("Not enough data in one or both splits. Try a wider date range or different split %.")
                    else:
                        prices_is = prices_wf.iloc[:split_idx]
                        prices_oos = prices_wf.iloc[split_idx:]

                        is_start = prices_is.index[0].strftime("%Y-%m-%d")
                        is_end = prices_is.index[-1].strftime("%Y-%m-%d")
                        oos_start = prices_oos.index[0].strftime("%Y-%m-%d")
                        oos_end = prices_oos.index[-1].strftime("%Y-%m-%d")

                        st.info(
                            f"In-sample: **{is_start}** to **{is_end}** ({len(prices_is)} days)  |  "
                            f"Out-of-sample: **{oos_start}** to **{oos_end}** ({len(prices_oos)} days)"
                        )

                        # Optimize on in-sample
                        param_grid = _wf_param_grid(strategy)
                        best_params = None
                        best_return = -np.inf

                        n_wf_combos = len(param_grid)
                        _pb = st.progress(0.0, text=f"Optimizing in-sample... 0/{n_wf_combos}")

                        for i, p in enumerate(param_grid):
                            _pb.progress((i + 1) / n_wf_combos, text=f"Optimizing in-sample... {i + 1}/{n_wf_combos}")
                            try:
                                s_df_is = compute_strategy(strategy, prices_is, p)
                                if s_df_is.empty:
                                    continue
                                p_df_is, t_log_is = run_backtest(s_df_is, initial_capital=initial_capital)
                                m_is = compute_metrics(p_df_is, t_log_is, initial_capital)
                                if m_is["total_return_pct"] > best_return:
                                    best_return = m_is["total_return_pct"]
                                    best_params = p
                            except Exception:
                                pass

                        _pb.empty()

                        if best_params is None:
                            st.error("Optimization failed — no valid parameter combination found.")
                        else:
                            # Run best params on both splits
                            try:
                                s_df_is_best = compute_strategy(strategy, prices_is, best_params)
                                p_df_is_best, tlog_is_best = run_backtest(s_df_is_best, initial_capital=initial_capital)
                                m_is_best = compute_metrics(p_df_is_best, tlog_is_best, initial_capital)
                            except Exception as exc:
                                st.error(f"In-sample backtest failed: {exc}")
                                st.stop()

                            try:
                                s_df_oos = compute_strategy(strategy, prices_oos, best_params)
                                p_df_oos, tlog_oos = run_backtest(s_df_oos, initial_capital=initial_capital)
                                m_oos = compute_metrics(p_df_oos, tlog_oos, initial_capital)
                            except Exception as exc:
                                st.error(f"Out-of-sample backtest failed: {exc}")
                                st.stop()

                            # Run sidebar params on both splits for comparison
                            try:
                                s_df_is_sidebar = compute_strategy(strategy, prices_is, params_dict)
                                p_df_is_sidebar, tlog_is_sidebar = run_backtest(s_df_is_sidebar, initial_capital=initial_capital)
                                m_is_sidebar = compute_metrics(p_df_is_sidebar, tlog_is_sidebar, initial_capital)
                            except Exception:
                                m_is_sidebar = None

                            try:
                                s_df_oos_sidebar = compute_strategy(strategy, prices_oos, params_dict)
                                p_df_oos_sidebar, tlog_oos_sidebar = run_backtest(s_df_oos_sidebar, initial_capital=initial_capital)
                                m_oos_sidebar = compute_metrics(p_df_oos_sidebar, tlog_oos_sidebar, initial_capital)
                            except Exception:
                                m_oos_sidebar = None

                            st.session_state.tab4_results = {
                                "best_params": best_params,
                                "m_is_best": m_is_best,
                                "m_oos": m_oos,
                                "m_is_sidebar": m_is_sidebar,
                                "m_oos_sidebar": m_oos_sidebar,
                                "p_df_is_best": p_df_is_best,
                                "p_df_oos": p_df_oos,
                                "is_start": is_start,
                                "is_end": is_end,
                                "oos_start": oos_start,
                                "oos_end": oos_end,
                                "n_is": len(prices_is),
                                "n_oos": len(prices_oos),
                                "initial_capital": initial_capital,
                                "strategy": strategy,
                            }

        # Display walk-forward results
        if st.session_state.tab4_results is not None:
            t4 = st.session_state.tab4_results
            best_params = t4["best_params"]
            m_is = t4["m_is_best"]
            m_oos = t4["m_oos"]
            m_is_sb = t4["m_is_sidebar"]
            m_oos_sb = t4["m_oos_sidebar"]
            p_df_is = t4["p_df_is_best"]
            p_df_oos = t4["p_df_oos"]
            wf_cap = t4["initial_capital"]
            wf_strat = t4["strategy"]

            st.markdown("---")
            st.markdown(
                f"<p style='font-size:15px'>"
                f"<b>Best Params Found:</b> {_format_params(wf_strat, best_params)}"
                f"</p>",
                unsafe_allow_html=True,
            )

            # Overfitting warning
            is_ret = m_is["total_return_pct"]
            oos_ret = m_oos["total_return_pct"]
            if is_ret - oos_ret > 20:
                st.warning(
                    f"Overfitting detected: In-sample return ({is_ret:+.2f}%) exceeds "
                    f"out-of-sample return ({oos_ret:+.2f}%) by more than 20 percentage points."
                )

            # Metrics comparison
            st.markdown('<div class="section-header">Performance Comparison</div>', unsafe_allow_html=True)
            wf_col1, wf_col2 = st.columns(2)

            def _wf_metrics_block(label: str, m: dict, color: str):
                st.markdown(
                    f"<div style='border-left: 3px solid {color}; padding-left: 12px; margin-bottom: 8px;'>"
                    f"<b style='color:{color}'>{label}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                mc1, mc2, mc3 = st.columns(3)
                with mc1:
                    st.metric("Total Return", f"{m['total_return_pct']:+.2f}%")
                with mc2:
                    st.metric("Sharpe Ratio", f"{m['sharpe_ratio']:.3f}")
                with mc3:
                    st.metric("Max Drawdown", f"{m['max_drawdown_pct']:.2f}%")
                mc4, mc5, _ = st.columns(3)
                with mc4:
                    st.metric("Win Rate", f"{m['win_rate_pct']:.1f}%")
                with mc5:
                    st.metric("# Trades", str(m["num_trades"]))

            with wf_col1:
                _wf_metrics_block(
                    f"In-Sample ({t4['is_start']} → {t4['is_end']}, {t4['n_is']} days)",
                    m_is,
                    "#58a6ff",
                )
            with wf_col2:
                _wf_metrics_block(
                    f"Out-of-Sample ({t4['oos_start']} → {t4['oos_end']}, {t4['n_oos']} days)",
                    m_oos,
                    "#56d364",
                )

            # Sidebar params comparison (if available)
            if m_is_sb is not None and m_oos_sb is not None:
                st.markdown("---")
                st.markdown('<div class="section-header">Sidebar Params Comparison</div>', unsafe_allow_html=True)
                st.markdown(
                    f"<p style='color:#8b949e; font-size:13px'>"
                    f"Your current sidebar params: <b>{_format_params(wf_strat, params_dict)}</b>"
                    f"</p>",
                    unsafe_allow_html=True,
                )
                sb_col1, sb_col2 = st.columns(2)
                with sb_col1:
                    _wf_metrics_block("In-Sample (Sidebar Params)", m_is_sb, "#f0883e")
                with sb_col2:
                    _wf_metrics_block("Out-of-Sample (Sidebar Params)", m_oos_sb, "#e3b341")

            # Combined equity curve
            st.markdown("---")
            st.markdown('<div class="section-header">Combined Equity Curve</div>', unsafe_allow_html=True)

            wf_fig = go.Figure()

            # In-sample strategy (blue)
            wf_fig.add_trace(go.Scatter(
                x=p_df_is.index,
                y=p_df_is["portfolio_value"],
                name="Strategy (In-Sample)",
                line=dict(color="#58a6ff", width=2),
                hovertemplate="%{x|%Y-%m-%d}<br>Value: $%{y:,.2f}<extra></extra>",
            ))

            # Out-of-sample strategy (green)
            # Normalize OOS to start at the final IS value for a continuous curve
            is_final_val = p_df_is["portfolio_value"].iloc[-1]
            oos_scale = is_final_val / p_df_oos["portfolio_value"].iloc[0]
            oos_pv_scaled = p_df_oos["portfolio_value"] * oos_scale

            wf_fig.add_trace(go.Scatter(
                x=p_df_oos.index,
                y=oos_pv_scaled,
                name="Strategy (Out-of-Sample)",
                line=dict(color="#56d364", width=2),
                hovertemplate="%{x|%Y-%m-%d}<br>Value: $%{y:,.2f}<extra></extra>",
            ))

            # Shaded OOS region
            oos_x_start = p_df_oos.index[0]
            oos_x_end = p_df_oos.index[-1]
            wf_fig.add_vrect(
                x0=str(oos_x_start.date()), x1=str(oos_x_end.date()),
                fillcolor="rgba(86,211,100,0.05)",
                line_width=0,
                annotation_text="Out-of-Sample",
                annotation_position="top left",
            )

            # Vertical line at split
            wf_fig.add_vline(
                x=str(oos_x_start.date()),
                line_dash="dash",
                line_color="#484f58",
            )
            wf_fig.add_annotation(
                x=str(oos_x_start.date()),
                y=1,
                yref="paper",
                text="Split",
                showarrow=False,
                xanchor="left",
                font=dict(color="#484f58", size=12),
            )

            # Initial capital reference
            wf_fig.add_hline(
                y=wf_cap,
                line_dash="dash",
                line_color="#484f58",
                annotation_text=f"Initial: ${wf_cap:,.0f}",
                annotation_position="bottom right",
            )

            _fig_layout(wf_fig, "Walk-Forward Equity Curve")
            wf_fig.update_layout(
                height=400,
                yaxis=dict(tickprefix="$", gridcolor="#21262d"),
            )
            st.plotly_chart(wf_fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Portfolio Backtester
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("## 💼 Portfolio Backtester")
    st.markdown(
        "Run the same strategy across multiple tickers with capital allocation weights."
    )

    portfolio_tickers_input = st.text_input(
        "Tickers (comma-separated)", "AAPL, MSFT, GOOGL, NVDA", key="portfolio_tickers_input"
    )

    weight_mode = st.radio("Allocation", ["Equal Weight", "Custom Weights"], horizontal=True, key="portfolio_weight_mode")

    # Parse tickers eagerly for custom weight inputs
    portfolio_tickers_list = [t.strip().upper() for t in portfolio_tickers_input.split(",") if t.strip()]

    custom_weights: dict = {}
    if weight_mode == "Custom Weights" and portfolio_tickers_list:
        st.markdown("**Weights (%) — should sum to 100**")
        weight_cols = st.columns(min(len(portfolio_tickers_list), 4))
        weight_sum = 0.0
        for i, tk in enumerate(portfolio_tickers_list):
            default_w = round(100.0 / len(portfolio_tickers_list), 1)
            w = weight_cols[i % 4].number_input(
                tk, min_value=0.0, max_value=100.0, value=default_w, step=0.5,
                key=f"portfolio_weight_{tk}_{i}",
            )
            custom_weights[tk] = w
            weight_sum += w

        if abs(weight_sum - 100.0) > 0.1:
            st.warning(f"Weights sum to {weight_sum:.1f}% — they will be normalized to 100%.")

    run_portfolio_btn = st.button("▶ Run Portfolio Backtest", key="run_portfolio_btn", use_container_width=True)

    if run_portfolio_btn:
        if not portfolio_tickers_list:
            st.error("Please enter at least one ticker.")
        elif start_date >= end_date:
            st.error("Start date must be before end date.")
        else:
            n_tickers = len(portfolio_tickers_list)

            # Compute allocation amounts
            if weight_mode == "Equal Weight":
                alloc_amounts = {tk: initial_capital / n_tickers for tk in portfolio_tickers_list}
                alloc_pcts = {tk: 100.0 / n_tickers for tk in portfolio_tickers_list}
            else:
                # Normalize custom weights
                total_w = sum(custom_weights.values())
                if total_w <= 0:
                    total_w = 1.0
                normalized = {tk: custom_weights.get(tk, 0.0) / total_w for tk in portfolio_tickers_list}
                alloc_amounts = {tk: initial_capital * normalized[tk] for tk in portfolio_tickers_list}
                alloc_pcts = {tk: normalized[tk] * 100.0 for tk in portfolio_tickers_list}

            portfolio_equity_curves = {}
            portfolio_bh_curves = {}
            per_ticker_metrics = []

            _pb = st.progress(0.0, text=f"Processing {portfolio_tickers_list[0]}... (1/{n_tickers})")

            for idx, tk in enumerate(portfolio_tickers_list):
                _pb.progress((idx + 1) / n_tickers, text=f"Processing {tk}... ({idx + 1}/{n_tickers})")
                try:
                    df_port = fetch_data(tk, str(start_date), str(end_date))
                    if df_port.empty:
                        st.warning(f"No data for {tk}, skipping.")
                        continue

                    prices_port = df_port["Close"].squeeze()
                    strat_df_port = compute_strategy(strategy, prices_port, params_dict)

                    if strat_df_port.empty:
                        st.warning(f"No signals for {tk}, skipping.")
                        continue

                    alloc_cap = alloc_amounts[tk]
                    p_df_port, tlog_port = run_backtest(
                        strat_df_port,
                        initial_capital=alloc_cap,
                        stop_loss_pct=stop_loss_pct,
                        take_profit_pct=take_profit_pct,
                    )
                    m_port = compute_metrics(p_df_port, tlog_port, alloc_cap)

                    portfolio_equity_curves[tk] = p_df_port["portfolio_value"]
                    portfolio_bh_curves[tk] = p_df_port["buy_hold_value"]

                    per_ticker_metrics.append({
                        "Ticker": tk,
                        "Allocation %": round(alloc_pcts[tk], 1),
                        "Allocated Capital": round(alloc_cap, 2),
                        "Total Return %": m_port["total_return_pct"],
                        "Ann. Return %": m_port["annualized_return_pct"],
                        "Sharpe": m_port["sharpe_ratio"],
                        "Max Drawdown %": m_port["max_drawdown_pct"],
                        "Win Rate %": m_port["win_rate_pct"],
                        "# Trades": m_port["num_trades"],
                    })

                except Exception as exc:
                    st.warning(f"Error processing {tk}: {exc}")

            _pb.empty()

            if portfolio_equity_curves:
                # Combine portfolio: align all series by date, forward-fill, sum
                all_pv = pd.DataFrame(portfolio_equity_curves)
                all_pv = all_pv.fillna(method="ffill").fillna(method="bfill")
                combined_pv = all_pv.sum(axis=1)

                all_bh = pd.DataFrame(portfolio_bh_curves)
                all_bh = all_bh.fillna(method="ffill").fillna(method="bfill")
                combined_bh = all_bh.sum(axis=1)

                # Build synthetic portfolio_df for metrics
                combined_portfolio_df = pd.DataFrame({
                    "portfolio_value": combined_pv,
                    "buy_hold_value": combined_bh,
                })

                # Dummy trade log for portfolio-level metrics
                dummy_trade_log = pd.DataFrame(columns=["Action", "Price", "Shares", "Portfolio Value"])
                portfolio_m = compute_metrics(combined_portfolio_df, dummy_trade_log, initial_capital)

                st.session_state.tab5_results = {
                    "combined_pv": combined_pv,
                    "combined_bh": combined_bh,
                    "individual_pv": portfolio_equity_curves,
                    "alloc_pcts": alloc_pcts,
                    "per_ticker_metrics": per_ticker_metrics,
                    "portfolio_metrics": portfolio_m,
                    "initial_capital": initial_capital,
                    "tickers": list(portfolio_equity_curves.keys()),
                }
            else:
                st.error("No valid tickers produced results.")

    # Display portfolio results
    if st.session_state.tab5_results is not None:
        t5 = st.session_state.tab5_results
        combined_pv = t5["combined_pv"]
        combined_bh = t5["combined_bh"]
        individual_pv = t5["individual_pv"]
        alloc_pcts = t5["alloc_pcts"]
        per_ticker_metrics = t5["per_ticker_metrics"]
        pm = t5["portfolio_metrics"]
        port_cap = t5["initial_capital"]
        port_tickers = t5["tickers"]

        # Portfolio-level metrics
        st.markdown("---")
        st.markdown('<div class="section-header">Portfolio-Level Metrics</div>', unsafe_allow_html=True)

        pm_c1, pm_c2, pm_c3, pm_c4 = st.columns(4)
        with pm_c1:
            st.metric("Total Return", f"{pm['total_return_pct']:+.2f}%")
        with pm_c2:
            st.metric("Sharpe Ratio", f"{pm['sharpe_ratio']:.3f}")
        with pm_c3:
            st.metric("Max Drawdown", f"{pm['max_drawdown_pct']:.2f}%")
        with pm_c4:
            st.metric("Final Value", f"${pm['final_value']:,.2f}")

        # Combined equity curve + individual curves
        st.markdown("---")
        st.markdown('<div class="section-header">Portfolio Equity Curve</div>', unsafe_allow_html=True)

        MULTI_COLORS_PORT = [
            "#58a6ff", "#f0883e", "#56d364", "#bc8cff",
            "#e3b341", "#f85149", "#79c0ff", "#ffa657",
        ]

        port_fig = go.Figure()

        # Individual dashed curves
        for i, tk in enumerate(port_tickers):
            if tk in individual_pv:
                color = MULTI_COLORS_PORT[i % len(MULTI_COLORS_PORT)]
                port_fig.add_trace(go.Scatter(
                    x=individual_pv[tk].index,
                    y=individual_pv[tk].values,
                    name=f"{tk} (individual)",
                    line=dict(color=color, width=1, dash="dash"),
                    opacity=0.6,
                    hovertemplate=f"%{{x|%Y-%m-%d}}<br>{tk}: $%{{y:,.2f}}<extra></extra>",
                ))

        # Combined portfolio (bold)
        port_fig.add_trace(go.Scatter(
            x=combined_pv.index,
            y=combined_pv.values,
            name="Portfolio Total",
            line=dict(color="#ffffff", width=2.5),
            hovertemplate="%{x|%Y-%m-%d}<br>Portfolio: $%{y:,.2f}<extra></extra>",
        ))

        # Combined buy & hold
        port_fig.add_trace(go.Scatter(
            x=combined_bh.index,
            y=combined_bh.values,
            name="Buy & Hold Total",
            line=dict(color="#e3b341", width=2, dash="dot"),
            hovertemplate="%{x|%Y-%m-%d}<br>B&H: $%{y:,.2f}<extra></extra>",
        ))

        port_fig.add_hline(
            y=port_cap,
            line_dash="dash",
            line_color="#484f58",
            annotation_text=f"Initial: ${port_cap:,.0f}",
            annotation_position="bottom right",
        )

        _fig_layout(port_fig, "Portfolio Equity Curve")
        port_fig.update_layout(
            height=420,
            yaxis=dict(tickprefix="$", gridcolor="#21262d"),
        )
        st.plotly_chart(port_fig, use_container_width=True)

        # Allocation pie chart + per-ticker metrics side by side
        pie_col, _ = st.columns([1, 2])
        with pie_col:
            st.markdown('<div class="section-header">Allocation</div>', unsafe_allow_html=True)
            pie_fig = go.Figure(go.Pie(
                labels=list(alloc_pcts.keys()),
                values=list(alloc_pcts.values()),
                hole=0.4,
                marker=dict(colors=MULTI_COLORS_PORT[:len(alloc_pcts)]),
                textinfo="label+percent",
                hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
            ))
            _fig_layout(pie_fig, "Portfolio Allocation")
            pie_fig.update_layout(height=320, showlegend=False)
            st.plotly_chart(pie_fig, use_container_width=True)

        # Per-ticker metrics table
        st.markdown("---")
        st.markdown('<div class="section-header">Per-Ticker Metrics</div>', unsafe_allow_html=True)

        if per_ticker_metrics:
            port_metrics_df = pd.DataFrame(per_ticker_metrics)

            def style_port_return(val):
                color = "#56d364" if val >= 0 else "#f85149"
                return f"color: {color}; font-weight: bold;"

            styled_port = (
                port_metrics_df.style
                .applymap(style_port_return, subset=["Total Return %"])
                .format({
                    "Allocation %": "{:.1f}%",
                    "Allocated Capital": "${:,.2f}",
                    "Total Return %": "{:+.2f}%",
                    "Ann. Return %": "{:+.2f}%",
                    "Sharpe": "{:.3f}",
                    "Max Drawdown %": "{:.2f}%",
                    "Win Rate %": "{:.1f}%",
                    "# Trades": "{:d}",
                })
            )
            st.dataframe(styled_port, use_container_width=True, hide_index=True)

# ──────────────────────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#484f58; font-size:12px;'>"
    "Backtesting Dashboard · For educational purposes only. Not financial advice."
    "</div>",
    unsafe_allow_html=True,
)
