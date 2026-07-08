"""Backtest performance metrics."""

from __future__ import annotations

from decimal import Decimal
from math import sqrt

from src.backtest.models import BacktestFill, EquityPoint
from src.core.types import OrderSide

TRADING_DAYS_PER_YEAR = 252


def calculate_metrics(
    equity_curve: list[EquityPoint],
    fills: list[BacktestFill],
    initial_cash: Decimal,
) -> dict[str, float | int]:
    """Calculate common performance and trade metrics."""
    if not equity_curve:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe": 0.0,
            "total_fills": 0,
            "closed_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
        }

    final_equity = equity_curve[-1].equity
    total_return = (final_equity / initial_cash - Decimal("1")) * Decimal("100")

    first_date = equity_curve[0].timestamp
    last_date = equity_curve[-1].timestamp
    years = max((last_date - first_date).days / 365.25, 0)
    if years > 0 and final_equity > 0:
        cagr = (float(final_equity / initial_cash) ** (1 / years) - 1) * 100
    else:
        cagr = 0.0

    peak = equity_curve[0].equity
    max_drawdown = Decimal("0")
    returns: list[float] = []
    previous_equity: Decimal | None = None
    for point in equity_curve:
        if point.equity > peak:
            peak = point.equity
        if peak > 0:
            drawdown = (point.equity / peak - Decimal("1")) * Decimal("100")
            max_drawdown = min(max_drawdown, drawdown)
        if previous_equity and previous_equity > 0:
            returns.append(float(point.equity / previous_equity - Decimal("1")))
        previous_equity = point.equity

    sharpe = 0.0
    if len(returns) > 1:
        mean_return = sum(returns) / len(returns)
        variance = sum((r - mean_return) ** 2 for r in returns) / (len(returns) - 1)
        std_return = sqrt(variance)
        if std_return > 0:
            sharpe = mean_return / std_return * sqrt(TRADING_DAYS_PER_YEAR)

    sells = [f for f in fills if f.side == OrderSide.SELL and f.realized_pnl is not None]
    wins = [f.realized_pnl for f in sells if f.realized_pnl is not None and f.realized_pnl > 0]
    losses = [f.realized_pnl for f in sells if f.realized_pnl is not None and f.realized_pnl <= 0]
    closed_trades = len(sells)
    win_rate = len(wins) / closed_trades * 100 if closed_trades else 0.0
    gross_win = sum(wins, Decimal("0"))
    gross_loss = abs(sum(losses, Decimal("0")))
    profit_factor = float(gross_win / gross_loss) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0)

    return {
        "total_return_pct": round(float(total_return), 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(float(max_drawdown), 2),
        "sharpe": round(sharpe, 2),
        "total_fills": len(fills),
        "closed_trades": closed_trades,
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(profit_factor, 2),
        "final_equity": round(float(final_equity), 2),
    }
