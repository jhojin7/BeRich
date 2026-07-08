"""Historical market data helpers for backtests."""

from __future__ import annotations

from decimal import Decimal

import pandas as pd
import yfinance as yf

from src.broker.yfinance import to_yfinance_symbol
from src.core.types import Bar, Market


def dataframe_to_bars(symbol: str, market: Market, df: pd.DataFrame) -> list[Bar]:
    """Convert an OHLCV DataFrame into BeRich Bar objects."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    bars: list[Bar] = []
    for timestamp, row in df.iterrows():
        bars.append(
            Bar(
                symbol=symbol,
                market=market,
                open=Decimal(str(row["Open"])),
                high=Decimal(str(row["High"])),
                low=Decimal(str(row["Low"])),
                close=Decimal(str(row["Close"])),
                volume=int(row.get("Volume", 0) or 0),
                timestamp=(
                    timestamp.to_pydatetime()
                    if hasattr(timestamp, "to_pydatetime")
                    else timestamp
                ),
                timeframe="1d",
            )
        )
    return bars


def download_yfinance_bars(
    symbol: str,
    market: Market,
    start: str,
    end: str,
    auto_adjust: bool = False,
) -> list[Bar]:
    """Download daily yfinance bars for a symbol."""
    ticker = to_yfinance_symbol(symbol, market)
    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=auto_adjust,
        progress=False,
    )
    if df.empty:
        raise ValueError(f"No yfinance data for {symbol} ({market.value})")
    return dataframe_to_bars(symbol, market, df)
