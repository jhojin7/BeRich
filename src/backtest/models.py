"""Backtesting data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal

from src.core.types import Market, OrderSide


@dataclass(frozen=True)
class BacktestConfig:
    """Runtime settings for a historical backtest."""

    initial_cash: Decimal = Decimal("10000000")
    commission_bps: Decimal = Decimal("0")
    slippage_bps: Decimal = Decimal("0")
    max_position_weight: Decimal = Decimal("1.0")


@dataclass
class BacktestPosition:
    """Open simulated position state."""

    symbol: str
    market: Market
    quantity: int = 0
    avg_price: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")

    @property
    def is_open(self) -> bool:
        return self.quantity > 0

    def market_value(self, price: Decimal) -> Decimal:
        return Decimal(self.quantity) * price


@dataclass(frozen=True)
class BacktestFill:
    """A simulated order fill."""

    timestamp: datetime
    symbol: str
    market: Market
    side: OrderSide
    quantity: int
    price: Decimal
    commission: Decimal
    realized_pnl: Decimal | None = None
    reason: str | None = None
    rsi: float | None = None


@dataclass(frozen=True)
class EquityPoint:
    """Portfolio value at a point in historical time."""

    timestamp: datetime
    equity: Decimal
    cash: Decimal
    positions_value: Decimal


@dataclass
class BacktestResult:
    """Complete result of one backtest run."""

    strategy_name: str
    market: Market
    symbols: list[str]
    config: BacktestConfig
    fills: list[BacktestFill] = field(default_factory=list)
    equity_curve: list[EquityPoint] = field(default_factory=list)
    metrics: dict[str, float | int] = field(default_factory=dict)

    @property
    def final_equity(self) -> Decimal:
        if not self.equity_curve:
            return self.config.initial_cash
        return self.equity_curve[-1].equity
