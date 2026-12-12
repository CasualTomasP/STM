"""Assemble the run summary (summary.json): KPIs, risk strip, performance
summary (All / Long / Short), detailed statistics, regimes, benchmarks."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from stm import __version__
from stm.analytics import benchmarks, metrics
from stm.analytics.metrics import _f

FORMAT_VERSION = 1


def analyze(result, market=None, *, baseline: bool = True, overrides: dict | None = None) -> dict:
    cfg = result.config
    capital = cfg["capital"]
    eqm = metrics.equity_metrics(result.equity, capital, result.bars_per_year, result.days_per_year)
    trades = result.trades
    perf = {
        "all": metrics.trade_metrics(trades),
        "long": metrics.trade_metrics(trades[trades["side"] == "long"]) if len(trades) else {"total_trades": 0},
        "short": metrics.trade_metrics(trades[trades["side"] == "short"]) if len(trades) else {"total_trades": 0},
    }
    a = perf["all"]
    profile = result.profile
    tiers_on = profile.on("drawdown_tiers")
    ruin_dd = profile.get("drawdown_tiers", "kill_dd") / 100.0 if tiers_on else 0.5
    ror = metrics.risk_of_ruin(trades, result.equity, ruin_dd)

    risk_log = result.risk_log
    blocked = risk_log[risk_log["action"] == "blocked"] if len(risk_log) else risk_log
    shrunk = risk_log[risk_log["action"] == "shrunk"] if len(risk_log) else risk_log

    # benchmarks
    bh_pct = idx_pct = None
    sb, eb = cfg.get("start_bar", 0), cfg.get("end_bar")
    if market is not None:
        bh = benchmarks.buy_and_hold_curve(market, result.symbols, capital, sb, eb)
        bh_pct = (float(bh.iloc[-1]) / capital - 1.0) * 100.0
        idx_pct = benchmarks.index_return_pct(market, sb, eb)
    rnd = benchmarks.random_baseline(market, result, profile) if (baseline and market is not None) else None

    # regimes
    mreg = (getattr(market, "meta", None) or {}).get("regimes") or {} if market is not None else {}
    by_true = [] if mreg.get("too_short") else metrics.group_stats(trades, "true_regime")
    by_symbol = metrics.group_stats(trades, "symbol")
    by_symbol.sort(key=lambda x: -x["pnl"])
    exits = metrics.group_stats(trades, "exit_reason")

    yearly = metrics.yearly_returns(result.equity, capital)
    yearly_rows = []
    if market is not None:
        bh_series = benchmarks.buy_and_hold_curve(market, result.symbols, capital, sb, eb)
        bh_daily = bh_series.groupby(bh_series.index.normalize()).last()
        bh_year = bh_daily.groupby(bh_daily.index.year).last()
        bh_prev = bh_year.shift(1)
        bh_prev.iloc[0] = capital
        bh_y = (bh_year / bh_prev - 1.0) * 100.0
    else:
        bh_y = pd.Series(dtype=float)
    for y, v in yearly.items():
        yearly_rows.append({"year": int(y), "return_pct": _f(v), "buy_hold_pct": _f(bh_y.get(y))})

    gross_abs = a.get("gross_profit", 0.0) - a.get("gross_loss", 0.0) if a.get("total_trades") else 0.0
    eq_mean = float(result.equity["equity"].mean()) if len(result.equity) else capital
    detailed = {
        "cagr_pct": eqm["cagr_pct"], "volatility_pct": eqm["volatility_pct"], "calmar": eqm["calmar"],
        "exposure_pct": eqm["exposure_pct"], "time_in_market_pct": eqm["time_in_market_pct"],
        "trades_per_year": _f(a.get("total_trades", 0) / eqm["years"]) if eqm["years"] else None,
        "payoff": a.get("win_loss_ratio"),
        "expectancy": a.get("avg_trade"), "expectancy_r": a.get("expectancy_r"), "median_r": a.get("median_r"),
        "best_trade": a.get("largest_win"), "worst_trade": a.get("largest_loss"),
        "best_r": a.get("best_r"), "worst_r": a.get("worst_r"),
        "longest_win_streak": a.get("longest_win_streak"), "longest_loss_streak": a.get("longest_loss_streak"),
        "fees_pct_of_gross": _f(a.get("commission_paid", 0.0) / gross_abs * 100.0) if gross_abs else None,
        "turnover_per_year": _f(metrics.turnover(trades, eq_mean, eqm["years"])),
        "financing_paid": cfg.get("financing_paid", 0.0), "margin_calls": cfg.get("margin_calls", 0),
        "r_histogram": metrics.r_histogram(trades),
        "exits_by_reason": exits,
        "yearly": yearly_rows,
        "monthly": metrics.monthly_returns(result.equity, capital),
        "by_true_regime": by_true,
        "top_symbols": by_symbol[:5],
        "bottom_symbols": by_symbol[-5:][::-1] if len(by_symbol) > 5 else [],
    }

    market_info = None
    if market is not None:
        meta = getattr(market, "meta", {}) or {}
        spec = meta.get("spec", {})
        market_info = {
            "id": getattr(market, "id", ""), "preset": spec.get("preset"), "seed": spec.get("seed"),
            "symbols": spec.get("symbols"), "years": spec.get("years"), "timeframe": meta.get("timeframe"),
            "regimes": meta.get("regimes"),
            "index_realism": (meta.get("per_symbol", {}).get("INDEX") or {}).get("realism"),
            "generator": meta.get("generator"),
        }

    shadow = result.shadow_trades
    summary = {
        "format_version": FORMAT_VERSION,
        "meta": {
            "created": datetime.now().replace(microsecond=0).isoformat(),
            "app": f"stm {__version__}",
            "strategy": result.strategy,
            "params": result.params,
            "profile": profile.label,
            "profile_rules_on": profile.rules_on,
            "profile_rules_total": profile.rules_total,
            "overrides": overrides or {},
            "market_id": result.market_id,
            "symbols": result.symbols,
            "timeframe": result.timeframe,
            "first_bar": str(result.equity["timestamp"].iloc[0]) if len(result.equity) else None,
            "last_bar": str(result.equity["timestamp"].iloc[-1]) if len(result.equity) else None,
            "config": {k: v for k, v in cfg.items()},
            "notes": result.notes,
        },
        "kpi": {
            "net_profit": eqm["net_profit"], "net_profit_pct": eqm["net_profit_pct"],
            "cagr_pct": eqm["cagr_pct"], "max_drawdown_pct": eqm["max_drawdown_pct"],
            "sharpe": eqm["sharpe"], "trades": a.get("total_trades", 0),
            "win_rate_pct": a.get("percent_profitable", 0.0),
        },
        "risk_metrics": {
            "calmar": eqm["calmar"], "ulcer": eqm["ulcer"], "cvar95_pct": eqm["cvar95_pct"],
            "longest_dd_bars": eqm["longest_dd_bars"], "longest_dd_recovery_bars": eqm["longest_dd_recovery_bars"],
            "longest_dd_recovered": eqm["longest_dd_recovered"],
            "max_losing_streak": a.get("longest_loss_streak"),
            "risk_of_ruin_pct": _f(ror * 100.0) if ror is not None else None,
            "risk_of_ruin_threshold_pct": ruin_dd * 100.0,
            "avg_heat_pct": eqm["avg_heat_pct"], "max_heat_pct": eqm["max_heat_pct"],
            "time_in_market_pct": eqm["time_in_market_pct"],
            "avg_mae_r": a.get("avg_mae_r"), "avg_mfe_r": a.get("avg_mfe_r"),
            "blocked": int(len(blocked)), "shrunk": int(len(shrunk)),
            "blocked_by_rule": {k: int(v) for k, v in blocked.groupby("rule").size().items()} if len(blocked) else {},
            "shrunk_by_rule": {k: int(v) for k, v in shrunk.groupby("rule").size().items()} if len(shrunk) else {},
            "shown": dict(profile.metrics),
        },
        "equity": eqm,
        "performance": perf,
        "detailed": detailed,
        "benchmarks": {
            "buy_hold_return_pct": _f(bh_pct), "index_return_pct": _f(idx_pct),
            "edge_vs_buy_hold_pct": _f(eqm["net_profit_pct"] - bh_pct) if bh_pct is not None else None,
            "random_entry": rnd,
            "edge_vs_random_pct": _f(eqm["net_profit_pct"] - rnd["return_pct"]) if rnd else None,
        },
        "shadow": {
            "trades": int(len(shadow)),
            "pnl": float(shadow["pnl"].sum()) if len(shadow) else 0.0,
            "avg_r": _f(np.nanmean(shadow["r"])) if len(shadow) and shadow["r"].notna().any() else None,
        },
        "halts": [{"time": str(h["time"]), "rule": h["rule"], "reason": h["reason"]}
                  for h in result.halts.to_dict("records")],
        "market": market_info,
        "verdict": None,
    }
    return summary
