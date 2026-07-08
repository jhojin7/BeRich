"""Core historical backtesting engine."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
import pandas as pd

from src.backtest.metrics import calculate_metrics
from src.backtest.models import (
    BacktestConfig,
    BacktestFill,
    BacktestPosition,
    BacktestResult,
    EquityPoint,
)
from src.core.types import Bar, Fill, OrderSide, Signal, SignalType
from src.strategy.base import BaseStrategy


class BacktestEngine:
    """Run BeRich strategies over historical daily bars.

    The engine intentionally works at the strategy/signal/fill layer instead of
    copying strategy rules into a separate script. This keeps backtests aligned
    with paper/live strategy behavior while still using deterministic historical
    data and an in-memory simulated portfolio.
    """

    def __init__(self, config: BacktestConfig | None = None):
        self.config = config or BacktestConfig()
        self.cash = self.config.initial_cash
        self.positions: dict[str, BacktestPosition] = {}
        self.fills: list[BacktestFill] = []
        self.equity_curve: list[EquityPoint] = []
        self._last_prices: dict[str, Decimal] = {}

    async def run(
        self,
        strategy: BaseStrategy,
        historical_bars: Mapping[str, list[Bar]],
    ) -> BacktestResult:
        """Run a strategy over chronological historical bars."""
        self._reset()
        symbols = [symbol for symbol, bars in historical_bars.items() if bars]
        warmup_bars: dict[str, list[Bar]] = {}
        remaining_by_symbol: dict[str, list[Bar]] = {}

        for symbol in symbols:
            bars = sorted(historical_bars[symbol], key=lambda bar: bar.timestamp)
            warmup = min(strategy.required_history, len(bars))
            warmup_bars[symbol] = bars[:warmup]
            remaining_by_symbol[symbol] = bars[warmup:]
            if warmup:
                self._last_prices[symbol] = bars[warmup - 1].close

        strategy.initialize(warmup_bars)

        timeline: list[Bar] = sorted(
            [bar for bars in remaining_by_symbol.values() for bar in bars],
            key=lambda bar: bar.timestamp,
        )

        for bar in timeline:
            if bar.symbol not in strategy.symbols:
                continue

            self._last_prices[bar.symbol] = bar.close
            self._feed_bar(strategy, bar)
            signal = await strategy.calculate_signal(bar.symbol)
            if signal:
                await self._execute_signal(strategy, signal, bar)
            self._record_equity(bar.timestamp)

        if timeline:
            self._record_equity(timeline[-1].timestamp)

        metrics = calculate_metrics(self.equity_curve, self.fills, self.config.initial_cash)
        return BacktestResult(
            strategy_name=strategy.name,
            market=strategy.market,
            symbols=symbols,
            config=self.config,
            fills=list(self.fills),
            equity_curve=list(self.equity_curve),
            metrics=metrics,
        )

    def _reset(self) -> None:
        self.cash = self.config.initial_cash
        self.positions = {}
        self.fills = []
        self.equity_curve = []
        self._last_prices = {}

    def _feed_bar(self, strategy: BaseStrategy, bar: Bar) -> None:
        """Append a historical bar to the strategy without using wall-clock time."""
        if hasattr(strategy, "_current_time"):
            setattr(strategy, "_current_time", bar.timestamp)

        if hasattr(strategy, "_daily_bars"):
            daily_bars: dict[str, pd.DataFrame] = getattr(strategy, "_daily_bars")
            new_row = pd.DataFrame(
                [
                    {
                        "timestamp": bar.timestamp,
                        "open": float(bar.open),
                        "high": float(bar.high),
                        "low": float(bar.low),
                        "close": float(bar.close),
                        "volume": bar.volume,
                    }
                ]
            ).set_index("timestamp")
            if bar.symbol in daily_bars and not daily_bars[bar.symbol].empty:
                daily_bars[bar.symbol] = pd.concat([daily_bars[bar.symbol], new_row]).tail(500)
            else:
                daily_bars[bar.symbol] = new_row
        else:
            strategy.update_bar(bar)

    async def _execute_signal(self, strategy: BaseStrategy, signal: Signal, bar: Bar) -> None:
        if signal.signal_type == SignalType.ENTRY_LONG:
            await self._buy(strategy, signal, bar)
        elif signal.signal_type == SignalType.EXIT_LONG:
            await self._sell(strategy, signal, bar)

    async def _buy(self, strategy: BaseStrategy, signal: Signal, bar: Bar) -> None:
        fill_price = self._slipped_price(bar.close, OrderSide.BUY)
        if fill_price <= 0:
            return

        portfolio_value = self._portfolio_value()
        position = self.positions.get(bar.symbol)
        current_value = Decimal("0")
        if position and position.is_open:
            current_value = position.market_value(fill_price)

        max_value = portfolio_value * self.config.max_position_weight
        remaining_room = max(Decimal("0"), max_value - current_value)
        buy_amount = min(self.cash, remaining_room * Decimal(str(signal.strength)))
        if buy_amount <= 0:
            return

        commission_rate = self.config.commission_bps / Decimal("10000")
        quantity = int(buy_amount / (fill_price * (Decimal("1") + commission_rate)))
        if quantity <= 0:
            return

        gross = fill_price * Decimal(quantity)
        commission = gross * commission_rate
        total_cost = gross + commission
        if total_cost > self.cash:
            return

        self.cash -= total_cost
        if not position:
            position = BacktestPosition(symbol=bar.symbol, market=bar.market)
            self.positions[bar.symbol] = position

        old_cost = position.avg_price * Decimal(position.quantity)
        new_quantity = position.quantity + quantity
        position.avg_price = (old_cost + gross) / Decimal(new_quantity)
        position.quantity = new_quantity

        backtest_fill = BacktestFill(
            timestamp=bar.timestamp,
            symbol=bar.symbol,
            market=bar.market,
            side=OrderSide.BUY,
            quantity=quantity,
            price=fill_price,
            commission=commission,
            reason=signal.metadata.get("reason"),
            rsi=signal.metadata.get("rsi"),
        )
        self.fills.append(backtest_fill)
        await strategy.on_fill(self._to_strategy_fill(backtest_fill))

    async def _sell(self, strategy: BaseStrategy, signal: Signal, bar: Bar) -> None:
        position = self.positions.get(bar.symbol)
        if not position or not position.is_open:
            return

        if signal.metadata.get("is_final"):
            quantity = position.quantity
        else:
            quantity = int(position.quantity * Decimal(str(signal.strength or 1.0)))
            quantity = max(1, min(position.quantity, quantity))

        fill_price = self._slipped_price(bar.close, OrderSide.SELL)
        gross = fill_price * Decimal(quantity)
        commission = gross * (self.config.commission_bps / Decimal("10000"))
        proceeds = gross - commission
        realized_pnl = (fill_price - position.avg_price) * Decimal(quantity) - commission

        self.cash += proceeds
        position.quantity -= quantity
        position.realized_pnl += realized_pnl
        if position.quantity <= 0:
            del self.positions[bar.symbol]

        backtest_fill = BacktestFill(
            timestamp=bar.timestamp,
            symbol=bar.symbol,
            market=bar.market,
            side=OrderSide.SELL,
            quantity=quantity,
            price=fill_price,
            commission=commission,
            realized_pnl=realized_pnl,
            reason=signal.metadata.get("reason"),
            rsi=signal.metadata.get("rsi"),
        )
        self.fills.append(backtest_fill)
        await strategy.on_fill(self._to_strategy_fill(backtest_fill))

    def _slipped_price(self, price: Decimal, side: OrderSide) -> Decimal:
        slippage = self.config.slippage_bps / Decimal("10000")
        if side == OrderSide.BUY:
            return price * (Decimal("1") + slippage)
        return price * (Decimal("1") - slippage)

    def _portfolio_value(self) -> Decimal:
        positions_value = Decimal("0")
        for symbol, position in self.positions.items():
            if price := self._last_prices.get(symbol):
                positions_value += position.market_value(price)
        return self.cash + positions_value

    def _record_equity(self, timestamp: datetime) -> None:
        positions_value = Decimal("0")
        for symbol, position in self.positions.items():
            price = self._last_prices.get(symbol, position.avg_price)
            positions_value += position.market_value(price)
        self.equity_curve.append(
            EquityPoint(
                timestamp=timestamp,
                equity=self.cash + positions_value,
                cash=self.cash,
                positions_value=positions_value,
            )
        )

    def _to_strategy_fill(self, fill: BacktestFill) -> Fill:
        return Fill(
            order_id=f"BT-{len(self.fills)}",
            symbol=fill.symbol,
            market=fill.market,
            side=fill.side,
            quantity=fill.quantity,
            price=fill.price,
            commission=fill.commission,
            timestamp=fill.timestamp,
            pnl=fill.realized_pnl,
            rsi=fill.rsi,
        )
