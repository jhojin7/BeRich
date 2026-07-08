#!/usr/bin/env python3
"""Run a historical BeRich strategy backtest."""

from __future__ import annotations

import argparse
import asyncio
import csv
import importlib
import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backtest import BacktestConfig, BacktestEngine
from src.backtest.data import download_yfinance_bars
from src.core.types import Market


def load_strategy_class(class_path: str):
    module_name, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def parse_params(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    path = Path(raw)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(raw)


def write_outputs(result, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(result.metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with (output_dir / "fills.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp",
                "symbol",
                "market",
                "side",
                "quantity",
                "price",
                "commission",
                "realized_pnl",
                "reason",
                "rsi",
            ],
        )
        writer.writeheader()
        for fill in result.fills:
            writer.writerow(
                {
                    "timestamp": fill.timestamp.isoformat(),
                    "symbol": fill.symbol,
                    "market": fill.market.value,
                    "side": fill.side.value,
                    "quantity": fill.quantity,
                    "price": float(fill.price),
                    "commission": float(fill.commission),
                    "realized_pnl": (
                        float(fill.realized_pnl)
                        if fill.realized_pnl is not None else ""
                    ),
                    "reason": fill.reason or "",
                    "rsi": fill.rsi if fill.rsi is not None else "",
                }
            )

    with (output_dir / "equity_curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["timestamp", "equity", "cash", "positions_value"],
        )
        writer.writeheader()
        for point in result.equity_curve:
            writer.writerow(
                {
                    "timestamp": point.timestamp.isoformat(),
                    "equity": float(point.equity),
                    "cash": float(point.cash),
                    "positions_value": float(point.positions_value),
                }
            )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy-class", default="src.strategy.builtin.rsi_mean_reversion.RSIMeanReversionStrategy")
    parser.add_argument("--symbols", required=True, help="Comma-separated symbols")
    parser.add_argument("--market", required=True, choices=[m.value for m in Market])
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--initial-cash", default="10000000")
    parser.add_argument("--commission-bps", default="0")
    parser.add_argument("--slippage-bps", default="0")
    parser.add_argument("--max-position-weight", default="1.0")
    parser.add_argument("--params", help="JSON string or path to JSON strategy params")
    parser.add_argument("--output-dir", default="reports/backtests/latest")
    args = parser.parse_args()

    market = Market.from_string(args.market)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    strategy_cls = load_strategy_class(args.strategy_class)
    params = parse_params(args.params)

    historical_bars = {
        symbol: download_yfinance_bars(symbol, market, args.start, args.end)
        for symbol in symbols
    }
    strategy = strategy_cls(symbols=symbols, market=market, params=params)
    engine = BacktestEngine(
        BacktestConfig(
            initial_cash=Decimal(args.initial_cash),
            commission_bps=Decimal(args.commission_bps),
            slippage_bps=Decimal(args.slippage_bps),
            max_position_weight=Decimal(args.max_position_weight),
        )
    )
    result = await engine.run(strategy, historical_bars)
    output_dir = Path(args.output_dir)
    write_outputs(result, output_dir)

    print(json.dumps(result.metrics, indent=2, ensure_ascii=False))
    print(f"outputs: {output_dir}")


if __name__ == "__main__":
    asyncio.run(main())
