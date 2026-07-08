from datetime import datetime, timedelta
from decimal import Decimal

import pytest

from src.backtest import BacktestConfig, BacktestEngine
from src.core.types import Bar, Market, Signal, SignalType
from src.strategy.base import BaseStrategy
from src.strategy.builtin.rsi_mean_reversion import RSIMeanReversionStrategy


class BuyThenSellStrategy(BaseStrategy):
    @property
    def name(self) -> str:
        return "BuyThenSell"

    @property
    def required_history(self) -> int:
        return 1

    async def calculate_signal(self, symbol: str):
        df = self.get_dataframe(symbol)
        if len(df) >= 2 and self.get_position(symbol) == 0:
            return Signal(
                signal_type=SignalType.ENTRY_LONG,
                symbol=symbol,
                market=self.market,
                strength=1.0,
                metadata={"reason": "first_bar"},
            )
        if len(df) >= 2 and self.get_position(symbol) > 0:
            return Signal(
                signal_type=SignalType.EXIT_LONG,
                symbol=symbol,
                market=self.market,
                strength=1.0,
                metadata={"reason": "third_bar"},
            )
        return None


def make_bar(symbol: str, offset: int, close: str) -> Bar:
    price = Decimal(close)
    return Bar(
        symbol=symbol,
        market=Market.NASDAQ,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=1000,
        timestamp=datetime(2024, 1, 1) + timedelta(days=offset),
        timeframe="1d",
    )


@pytest.mark.asyncio
async def test_backtest_engine_executes_entry_and_exit_signals():
    bars = [
        make_bar("AAPL", 0, "100"),
        make_bar("AAPL", 1, "110"),
        make_bar("AAPL", 2, "120"),
    ]
    strategy = BuyThenSellStrategy(["AAPL"], Market.NASDAQ)
    engine = BacktestEngine(BacktestConfig(initial_cash=Decimal("1000")))

    result = await engine.run(strategy, {"AAPL": bars})

    assert len(result.fills) == 2
    assert result.fills[0].quantity == 9
    assert result.fills[0].price == Decimal("110")
    assert result.fills[1].price == Decimal("120")
    assert result.metrics["final_equity"] == 1090.0
    assert result.metrics["total_return_pct"] == 9.0
    assert result.metrics["closed_trades"] == 1
    assert result.metrics["win_rate_pct"] == 100.0


@pytest.mark.asyncio
async def test_backtest_engine_sets_historical_time_for_rsi_strategy():
    bars = [make_bar("AAPL", i, str(100 - i)) for i in range(35)]
    strategy = RSIMeanReversionStrategy(
        ["AAPL"],
        Market.NASDAQ,
        params={
            "avg_down_levels": [(35, 0.5), (30, 0.3), (25, 0.2)],
            "sell_levels": [(70, 1.0)],
            "cooldown_days": 3,
        },
    )
    engine = BacktestEngine(BacktestConfig(initial_cash=Decimal("1000")))

    await engine.run(strategy, {"AAPL": bars})

    assert strategy._current_time == bars[-1].timestamp
