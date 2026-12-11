"""Signals a strategy returns from on_bar. The risk layer turns them into orders.

Long / Short open (or reverse into) a position; Add increases an existing one
in its direction; Close exits. Prices are absolute levels.

Entry type:
  market (default)  fill at next bar's open (or this close with process_orders_on_close)
  limit=price       fill only if the next bar trades at or through the limit
  trigger=price     stop entry: fill once price trades through the trigger
  trigger + limit   stop-limit
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Signal:
    tag: str = ""
    symbol: str | None = None  # default: the symbol on_bar was called for


@dataclass(frozen=True)
class Entry(Signal):
    stop: float | None = None      # protective stop (also defines 1 R)
    target: float | None = None    # take-profit level
    trail: float | None = None     # trailing stop distance in price units
    limit: float | None = None
    trigger: float | None = None
    valid_bars: int = 1            # how long a limit / stop entry order stays alive
    size_pct: float | None = None  # target notional in % of equity (skips sizing method)

    @property
    def direction(self) -> int:  # pragma: no cover - overridden
        raise NotImplementedError


@dataclass(frozen=True)
class Long(Entry):
    @property
    def direction(self) -> int:
        return 1


@dataclass(frozen=True)
class Short(Entry):
    @property
    def direction(self) -> int:
        return -1


@dataclass(frozen=True)
class Add(Entry):
    """Scale into the open position (same direction). Ignored if flat."""

    @property
    def direction(self) -> int:
        return 0


@dataclass(frozen=True)
class Close(Signal):
    """Exit the open position at the next fill (market)."""
    fraction: float = 1.0


@dataclass(frozen=True)
class UpdateStop(Signal):
    """Move the protective stop of the open position (only ever tightens it).
    Used for trailing exits defined as a level, e.g. Chandelier or highest close - 3 ATR."""
    stop: float = 0.0
