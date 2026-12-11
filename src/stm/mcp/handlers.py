"""The 9 MCP tools. Each works directly on the workspace and writes the activity log."""

from __future__ import annotations

import math
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError

DESCRIPTIONS = {
    "read_strategy": "Read a strategy: its code (strategy.py or strategy.yaml), params.yaml, presets, parameter spec "
                     "and version. Library strategies are read-only.",
    "edit_strategy": "Edit a user strategy file (strategy.py, strategy.yaml or params.yaml). Give the full new "
                     "`content`, or `patch` = [{\"old\": exact text, \"new\": replacement}] with each old text "
                     "occurring exactly once. Saves a new version (the old one is kept and can be restored). "
                     "Writing strategy.py / strategy.yaml for an id that does not exist creates the strategy.",
    "run_backtest": "Backtest a strategy (id, id@preset, id@version or a+b) on a saved market (id, 'latest', or "
                    "'preset · seed') under a risk profile; optional params and Costs & sizing overrides "
                    "(sizing_method, risk_per_trade, commission, slippage). `intrabar` decides on the forming bar "
                    "(sub-bar replay); `decision_mode` per_second | fast only differs on days with tick data; "
                    "`fine_tune` also downloads the trades of the run's last 5 sessions (real US markets) and "
                    "replays them tick by tick (can take minutes). Saves the run and returns its summary.",
    "get_results": "Summary of a saved run (KPIs, risk metrics, benchmarks, results by true regime, "
                   "exits by reason) plus its first trades. run_id 'latest' = newest run.",
    "list_markets": "List the saved generated markets with preset, seed, size and realism-check status.",
    "get_risk_profile": "All 26 rules of a risk profile (on/off and values) with its version.",
    "set_risk_profile": "Change risk-profile rules, e.g. {\"max_heat.pct\": 4, \"cooldown.on\": true}; saves a new "
                        "profile version and returns the changes.",
    "list_risk_profiles": "List risk profiles with version and number of active rules.",
    "get_blocked_trades": "The risk layer's blocked / shrunk trade log of a run (rule and reason per signal) with "
                          "counts by rule. run_id 'latest' = newest run.",
}


def _f(v, d=2):
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return v
    return round(x, d) if math.isfinite(x) else None


def _clean(o):
    from stm.api.deps import clean
    return clean(o)


def _guard(fn):
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except ToolError:
            raise
        except (LookupError, ValueError, TypeError) as exc:
            raise ToolError(str(exc).strip("'\"")) from None
    return wrapper


def make(name: str, ws):
    """Build the tool function for `name` bound to the workspace."""
    from stm.engine.risk import store as rstore
    from stm.generator import storage
    from stm.strategies import registry, userstore
    from stm.workspace import runs as runstore

    store = ws.store

    # -- helpers -----------------------------------------------------------------------
    def resolve_market(market: str) -> str:
        items = storage.list_saved(store)
        if not items:
            raise ToolError("no saved markets: generate one in the app (Market screen) or with `stm market new`")
        m = (market or "latest").strip()
        if m in ("latest", ""):
            return items[0]["id"]
        ids = {i["id"] for i in items}
        if m in ids:
            return m
        norm = m.replace("·", " ").split()
        for i in items:                                      # "realistic · 42" / "realistic 42"
            lab = i["label"].replace("·", " ").split()
            if lab == norm or (len(norm) == 1 and lab[0] == norm[0]):
                return i["id"]
        raise ToolError(f"market {market!r} not found; markets: " + ", ".join(f"{i['label']} ({i['id']})" for i in items[:10]))

    def resolve_run(run_id: str) -> str:
        if run_id in ("latest", "", None):
            rows = runstore.list_runs(store)
            if not rows:
                raise ToolError("no runs yet: use run_backtest")
            return rows[-1]["run_id"]
        return run_id

    def run_summary(run_id: str, summary: dict, trades=None, n_trades: int = 20) -> dict:
        k, rm, b, d = summary["kpi"], summary["risk_metrics"], summary["benchmarks"], summary["detailed"]
        out = {
            "run_id": run_id, "strategy": summary["meta"]["strategy"], "params": summary["meta"]["params"],
            "risk_profile": summary["meta"]["profile"], "overrides": summary["meta"].get("overrides") or {},
            "market": summary["meta"]["market_id"],
            "period": f"{(summary['meta'].get('first_bar') or '')[:10]} .. {(summary['meta'].get('last_bar') or '')[:10]}",
            "kpi": {"net_profit": _f(k["net_profit"]), "return_pct": _f(k["net_profit_pct"]), "cagr_pct": _f(k["cagr_pct"]),
                    "max_drawdown_pct": _f(k["max_drawdown_pct"]), "sharpe": _f(k["sharpe"]), "trades": k["trades"],
                    "win_rate_pct": _f(k["win_rate_pct"], 1)},
            "risk": {"calmar": _f(rm["calmar"]), "ulcer": _f(rm["ulcer"]), "cvar95_pct": _f(rm["cvar95_pct"]),
                     "longest_drawdown_bars": rm["longest_dd_bars"], "risk_of_ruin_pct": _f(rm["risk_of_ruin_pct"], 1),
                     "avg_heat_pct": _f(rm["avg_heat_pct"], 1), "max_heat_pct": _f(rm["max_heat_pct"], 1),
                     "avg_mae_r": _f(rm["avg_mae_r"]), "avg_mfe_r": _f(rm["avg_mfe_r"]),
                     "blocked": rm["blocked"], "shrunk": rm["shrunk"], "blocked_by_rule": rm["blocked_by_rule"]},
            "benchmarks": {"buy_hold_return_pct": _f(b["buy_hold_return_pct"]),
                           "edge_vs_buy_hold_pct": _f(b["edge_vs_buy_hold_pct"]),
                           "random_entry_return_pct": _f((b.get("random_entry") or {}).get("return_pct")),
                           "edge_vs_random_pct": _f(b.get("edge_vs_random_pct"))},
            "profit_factor": _f(summary["performance"]["all"].get("profit_factor")),
            "expectancy_r": _f(summary["performance"]["all"].get("expectancy_r")),
            "by_true_regime": [{"regime": g["key"], "trades": g["trades"], "avg_r": _f(g["avg_r"]), "pnl": _f(g["pnl"])}
                               for g in d.get("by_true_regime", [])],
            "exits_by_reason": [{"reason": g["key"], "trades": g["trades"], "avg_r": _f(g["avg_r"])} for g in d.get("exits_by_reason", [])],
            "verdict": summary.get("verdict"), "notes": summary["meta"].get("notes", []),
        }
        if trades is not None:
            cols = ["entry_time", "exit_time", "symbol", "side", "qty", "entry_price", "exit_price", "pnl", "r",
                    "mae_r", "mfe_r", "exit_reason", "tag", "true_regime"]
            out["trades"] = _clean(trades[[c for c in cols if c in trades]].head(n_trades).to_dict("records"))
        return _clean(out)

    # -- tools ---------------------------------------------------------------------------
    @_guard
    def read_strategy(strategy: str) -> dict[str, Any]:
        """Read a strategy's code, params, presets and spec."""
        base = strategy.split("@", 1)[0].strip()
        cls = registry.get_class(strategy, store)
        kind = userstore.kind(store, base)
        out = {"id": base, "version": cls.version, "family": cls.family, "description": cls.description,
               "source": "mine" if kind else "library (read-only)", "kind": kind or "python",
               "params": [p.to_dict() for p in cls.params], "constraints": list(cls.constraints),
               "presets": {p: userstore.load_preset(store, base, p) for p in userstore.list_presets(store, base)}}
        if kind:
            code = userstore.code_file(store, base)
            out["files"] = {code.name: code.read_text(encoding="utf-8"),
                            "params.yaml": userstore.read_file(store, base, "params.yaml")}
            out["versions"] = userstore.history(store, base)
        else:
            import inspect
            out["files"] = {"strategy.py": inspect.getsource(cls)}
            out["note"] = "Library strategies are read-only; write strategy.py under a new id with edit_strategy to make your own."
        ws.log(f"Claude read {base}")
        return out

    @_guard
    def edit_strategy(strategy: str, file: str = "", content: str | None = None,
                      patch: list[dict[str, str]] | None = None, message: str = "") -> dict[str, Any]:
        """Edit (or create) a user strategy file; saves a new version."""
        base = strategy.split("@", 1)[0].strip()
        kind = userstore.kind(store, base)
        if kind is None:
            from stm.strategies.library import BUILTINS
            if base in BUILTINS:
                raise ToolError(f"{base} is a read-only library strategy; write strategy.py under a new id to make a copy")
            if content is None or file not in ("strategy.py", "strategy.yaml"):
                raise ToolError(f"strategy {base!r} does not exist; to create it give file 'strategy.py' or 'strategy.yaml' and the full content")
            userstore.create(store, base, kind_="yaml" if file.endswith(".yaml") else "python", content=content)
            cls = registry.get_class(base, store)
            ws.log(f"Claude created strategy {base} ({file})")
            return {"id": base, "file": file, "version": cls.version, "created": True}
        file = file or userstore.code_file(store, base).name
        old = userstore.read_file(store, base, file)
        if content is None and not patch:
            raise ToolError("give `content` (full new file) or `patch` ([{old, new}])")
        new = content if content is not None else old
        for i, p in enumerate(patch or []):
            o, n = p.get("old", ""), p.get("new", "")
            hits = new.count(o) if o else 0
            if hits != 1:
                raise ToolError(f"patch {i}: the old text occurs {hits} times (it must occur exactly once)")
            new = new.replace(o, n, 1)
        before = _param_snapshot(base)
        meta_before = userstore.read_meta(store, base).get("version")
        version = userstore.save_file(store, base, file, new, message=message or "edited by Claude", source="claude")
        # the saved code must still load; otherwise put the previous version back
        try:
            registry.get_class(base, store)
        except Exception as exc:
            userstore.save_file(store, base, file, old, message="reverted: Claude's edit did not load", source="claude")
            raise ToolError(f"the edit does not load ({exc}); the previous content was restored") from None
        after = _param_snapshot(base)
        changes = [f"{k} {before[k]} → {after[k]}" for k in after if k in before and before[k] != after[k]]
        if changes:
            ws.log("Claude set " + ", ".join(changes) + f" ({base} v{version})")
        else:
            ws.log(f"Claude edited {base}/{file} (v{meta_before} → v{version})")
        return {"id": base, "file": file, "version": version, "previous_version": meta_before,
                "param_changes": changes, "lines": len(new.splitlines())}

    def _param_snapshot(base: str) -> dict:
        try:
            cls, values, _ = registry.values_for(base, store)
            return {p.name: values.get(p.name, p.default) for p in cls.params}
        except Exception:
            return {}

    @_guard
    def run_backtest(strategy: str, market: str = "latest", params: dict[str, Any] | None = None,
                     risk_profile: str = "Normal", overrides: dict[str, Any] | None = None,
                     short_selling: bool = True, notes: str = "", intrabar: bool = False,
                     decision_mode: str = "per_second", fine_tune: bool = False,
                     instrument: str = "shares") -> dict[str, Any]:
        """Run, save and summarise a backtest."""
        from stm.workspace.runs import prepare_backtest

        execute = prepare_backtest(store, ws.cfg, strategy=strategy, market_id=resolve_market(market),
                                   params=params or {}, profile=risk_profile, overrides=overrides or {},
                                   shorts=short_selling, notes=notes or "run by Claude (MCP)", activity_source="claude",
                                   intrabar=intrabar, decision_mode=decision_mode, instrument=instrument)
        run_id = execute().run_id
        summary = runstore.load_summary(store, run_id)
        out = run_summary(run_id, summary)
        out["report"] = str(runstore.run_dir(store, run_id) / "report.html")
        if fine_tune:
            from stm.workspace import finetune

            ft = finetune.prepare(store, ws.cfg, run_id, decision_mode)()
            out["fine_tune"] = _clean({"window": ft["window"], "used_ticks": ft["used_ticks"], "counts": ft["counts"],
                                       "rows": ft["rows"][:50], "folder": str(finetune.out_dir(store, run_id))})
        return out

    @_guard
    def get_results(run_id: str = "latest", trades: int = 20) -> dict[str, Any]:
        """Summary + first trades of a saved run."""
        import pandas as pd

        rid = resolve_run(run_id)
        summary = runstore.load_summary(store, rid)
        f = runstore.run_dir(store, rid) / "trades.csv"
        tr = pd.read_csv(f) if f.is_file() and f.stat().st_size > 0 else None
        ws.log(f"Claude read results {rid}")
        return run_summary(rid, summary, tr, max(0, min(int(trades), 500)))

    @_guard
    def list_markets() -> dict[str, Any]:
        """Saved generated markets."""
        out = []
        for m in storage.list_saved(store):
            meta = storage.load_meta(store, m["id"])
            idx = (meta.get("per_symbol", {}).get("INDEX") or {}).get("realism") or {}
            checks = {c["key"]: c["status"] for c in idx.get("checks", [])}
            out.append({"id": m["id"], "label": m["label"], "symbols": m["symbols"], "years": m["years"],
                        "timeframe": m["timeframe"], "created": m["created"],
                        "regime_share": {r["name"]: _f(r["share"]) for r in _regime_table(meta.get("regimes"))},
                        "index_realism": checks})
        ws.log(f"Claude listed {len(out)} markets")
        return {"markets": out}

    @_guard
    def get_risk_profile(name: str = "Normal") -> dict[str, Any]:
        """All rules of a risk profile."""
        p = rstore.load(store, name)
        ws.log(f"Claude read risk profile {p.label}")
        return {"label": p.label, "rules_on": f"{p.rules_on} of {p.rules_total}", "rules": p.rules,
                "metrics_shown": p.metrics, "versions": rstore.history(store, p.name)}

    @_guard
    def set_risk_profile(name: str, changes: dict[str, Any], message: str = "") -> dict[str, Any]:
        """Change rules and save a new profile version."""
        p, lines = rstore.set_rules(store, name, changes, message=message or "changed by Claude (MCP)")
        if lines:
            ws.log(f"Claude set {name}: " + "; ".join(lines) + f" → {p.label}")
        return {"label": p.label, "changes": lines, "rules_on": f"{p.rules_on} of {p.rules_total}"}

    @_guard
    def list_risk_profiles() -> dict[str, Any]:
        """Risk profiles."""
        items = rstore.list_profiles(store)
        ws.log("Claude listed risk profiles")
        return {"profiles": [{"label": p["label"], "rules_on": f"{p['rules_on']} of {p['rules_total']}",
                              "builtin": p["builtin"]} for p in items]}

    @_guard
    def get_blocked_trades(run_id: str = "latest", limit: int = 100) -> dict[str, Any]:
        """Blocked / shrunk trade log of a run."""
        import pandas as pd

        rid = resolve_run(run_id)
        f = runstore.run_dir(store, rid) / "risk_log.csv"
        df = pd.read_csv(f) if f.is_file() and f.stat().st_size > 0 else pd.DataFrame(
            columns=["time", "symbol", "signal", "action", "rule", "reason", "requested_qty", "final_qty"])
        counts = {f"{a}: {r}": int(n) for (a, r), n in df.groupby(["action", "rule"]).size().items()} if len(df) else {}
        ws.log(f"Claude read the blocked-trade log of {rid}")
        return _clean({"run_id": rid, "blocked": int((df["action"] == "blocked").sum()) if len(df) else 0,
                       "shrunk": int((df["action"] == "shrunk").sum()) if len(df) else 0, "by_rule": counts,
                       "rows": df.head(max(1, min(int(limit), 1000))).to_dict("records")})

    tools = {f.__name__: f for f in (read_strategy, edit_strategy, run_backtest, get_results, list_markets,
                                      get_risk_profile, set_risk_profile, list_risk_profiles, get_blocked_trades)}
    return tools[name]


def _regime_table(regimes):
    from stm.generator.labels import table
    return table(regimes)
