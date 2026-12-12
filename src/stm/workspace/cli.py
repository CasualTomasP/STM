"""`stm` command-line interface.

Commands: version, init, paths, config, mcp tools, market (new/presets/list/show/export).
Later milestones add market / run / sweep / robust / ui / mcp serve.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer

from stm import __version__
from stm import config as cfgmod
from stm.mcp import tools as mcp_tools
from stm.workspace.store import Store

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="StrategyTestMockUp: test trading strategies on generated markets.",
)
config_app = typer.Typer(no_args_is_help=True, help="Show configuration (stm.toml).")
mcp_app = typer.Typer(no_args_is_help=True, help="MCP server settings.")
market_app = typer.Typer(no_args_is_help=True, help="Generate, inspect and export synthetic markets.")
app.add_typer(config_app, name="config")
app.add_typer(mcp_app, name="mcp")
data_app = typer.Typer(no_args_is_help=True, help="Download and inspect real market data (market_data/).")
app.add_typer(market_app, name="market")
app.add_typer(data_app, name="data")
collect_app = typer.Typer(no_args_is_help=True, help="Record market data in its own process (never started by the app).")
ctrader_app = typer.Typer(no_args_is_help=True, help="cTrader Open API credentials.")
app.add_typer(collect_app, name="collect")
app.add_typer(ctrader_app, name="ctrader")

HomeOpt = typer.Option(None, "--home", help="App folder (default: STM_HOME, exe folder or nearest stm.toml).")


def _load(home: Optional[Path]) -> cfgmod.Config:
    try:
        cfg = cfgmod.load(home)
        from stm.marketdata import build
        build.set_root(cfg.root)            # the user's stocks.json lives in the workspace
        return cfg
    except cfgmod.ConfigError as exc:
        typer.secho(f"Config error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(f"stm {__version__}")


@app.command()
def init(
    home: Optional[Path] = HomeOpt,
    force: bool = typer.Option(False, "--force", help="Overwrite an existing stm.toml with defaults."),
) -> None:
    """Create stm.toml (if missing) and the db/ and exports/ folders."""
    root = (home or cfgmod.find_app_root()).resolve()
    existed = (root / cfgmod.CONFIG_NAME).is_file()
    path = cfgmod.write_default(root, overwrite=force)
    if not existed or force:
        typer.echo(f"wrote   {path}")
    else:
        typer.echo(f"kept    {path}")
    cfg = _load(root)
    store = Store.from_config(cfg)
    created = store.init()
    for p in created:
        typer.echo(f"created {p}")
    from stm.strategies import examples
    for path in examples.install(store):
        typer.echo(f"example  {path}")
    typer.echo("ready")


@app.command()
def paths(home: Optional[Path] = HomeOpt) -> None:
    """Show resolved app, data and export paths."""
    cfg = _load(home)
    store = Store.from_config(cfg)
    rows = [
        ("app", cfg.root),
        ("config", cfg.path),
        ("db", store.db_dir),
        ("  markets", store.markets_dir),
        ("  runs", store.runs_dir),
        ("  strategies", store.strategies_dir),
        ("  risk_profiles", store.risk_profiles_dir),
        ("  run_log", store.run_log_path),
        ("  mcp_activity", store.activity_log_path),
        ("exports", store.exports_dir),
        ("  market", store.export_dir("market")),
        ("  strategy", store.export_dir("strategy")),
        ("  runs", store.export_dir("runs")),
    ]
    for name, p in rows:
        typer.echo(f"{name:<16} {p}")
    missing = store.missing()
    if missing:
        typer.secho(f"{len(missing)} folder(s) missing; run `stm init`", fg=typer.colors.YELLOW)


@config_app.command("show")
def config_show(
    home: Optional[Path] = HomeOpt,
    as_json: bool = typer.Option(False, "--json", help="Print as JSON."),
) -> None:
    """Print the effective configuration (defaults merged with stm.toml)."""
    cfg = _load(home)
    if as_json:
        typer.echo(json.dumps(cfg.data, indent=2))
    else:
        import tomli_w

        typer.echo(f"# {cfg.path}{'' if cfg.path.is_file() else ' (not found, defaults)'}")
        typer.echo(tomli_w.dumps(cfg.data))


@mcp_app.command("serve")
def mcp_serve(home: Optional[Path] = HomeOpt) -> None:
    """MCP stdio server for Claude Desktop (started by Claude Desktop from claude_desktop_config.json)."""
    from stm.mcp.server import serve

    _load(home)
    serve(home)


@mcp_app.command("config")
def mcp_config(home: Optional[Path] = HomeOpt) -> None:
    """Print the claude_desktop_config.json entry for this workspace."""
    import json as _json
    import shutil as _shutil
    import sys as _sys

    root = str(_load(home).root)
    if getattr(_sys, "frozen", False):
        from stm.config import cli_executable
        entry = {"command": cli_executable(), "args": ["mcp", "serve", "--home", root]}
    elif _shutil.which("stm"):
        entry = {"command": "stm", "args": ["mcp", "serve", "--home", root]}
    else:
        entry = {"command": _sys.executable, "args": ["-m", "stm", "mcp", "serve", "--home", root]}
    typer.echo(_json.dumps({"mcpServers": {"stm": entry}}, indent=2))


@mcp_app.command("tools")
def mcp_tools_cmd(
    enable: list[str] = typer.Option([], "--enable", "-e", help="Tool to turn on (repeatable)."),
    disable: list[str] = typer.Option([], "--disable", "-d", help="Tool to turn off (repeatable)."),
    all_on: bool = typer.Option(False, "--all", help="Turn every tool on."),
    read_only: bool = typer.Option(False, "--read-only", help="Turn off tools that change state."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Show or change which tools the MCP server exposes (applies on next connection)."""
    cfg = _load(home)
    before = cfg.enabled_tools
    changing = bool(enable or disable or all_on or read_only)
    if changing:
        if all_on and read_only:
            typer.secho("Use either --all or --read-only, not both.", fg=typer.colors.RED, err=True)
            raise typer.Exit(2)
        try:
            after = mcp_tools.apply_changes(
                before, enable, disable, all_on=all_on, read_only=read_only
            )
        except mcp_tools.UnknownToolError as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            raise typer.Exit(2) from exc
        change = mcp_tools.describe_change(before, after)
        if change:
            if not cfg.path.is_file():
                cfgmod.write_default(cfg.root)
            cfg.set_enabled_tools(after)
            store = Store.from_config(cfg)
            store.log_activity(f"Tools changed: {change}", source="user")
    after = cfg.enabled_tools
    for name in mcp_tools.TOOL_NAMES:
        mark = "on " if name in after else "off"
        typer.echo(f"[{mark}] {name}")
    typer.echo(f"{len(after)} of {len(mcp_tools.TOOL_NAMES)} on")
    if changing and after != before:
        typer.secho("Changes apply on next connection (restart the MCP server).", fg=typer.colors.YELLOW)
    elif changing:
        typer.echo("No change.")


def _store(home: Optional[Path]) -> Store:
    store = Store.from_config(_load(home))
    store.init()
    return store


def _fail(msg: str) -> None:
    typer.secho(msg, fg=typer.colors.RED, err=True)
    raise typer.Exit(2)


_STATUS_COLOURS = {"Pass": typer.colors.GREEN, "Watch": typer.colors.YELLOW, "Fail": typer.colors.RED}


def _fmt_check(c: dict) -> str:
    v = c["value"]
    if v is None:
        return "n/a"
    return f"{v * 100:.1f} %" if c["key"] == "annual_vol" else f"{v:.2f}"


def _print_market(meta: dict, symbol: str) -> None:
    spec = meta["spec"]
    typer.echo(f"market   {meta['id']}")
    typer.echo(f"preset   {spec['preset']} · seed {spec['seed']} · {spec['symbols']} symbols + INDEX"
               f" · {spec['years']:g}y · {meta['timeframe']} · {meta['n_bars']:,} bars")
    typer.echo(f"period   {meta['first_timestamp'][:10]} .. {meta['last_timestamp'][:10]}")
    pers = meta.get("personality") or {}
    if pers:
        pp = pers.get("process", {})
        typer.echo(f"character vol level x{pers.get('vol_level', 1):.2f} · bull drift {pers['bull']['drift'] * 100:+.0f} %"
                   f" / {pers['bull']['mean_len']:.0f} d · bear drift {pers.get('bear', {}).get('drift', 0) * 100:+.0f} %"
                   f" · GARCH {pp.get('garch_alpha', 0):.2f}/{pp.get('garch_beta', 0):.2f} · tails dof "
                   f"{pp.get('dof') or 0:.1f}")
    sh = meta.get("shocks") or {}
    if sh and (sh.get("halts") or sh.get("market_gaps") or sh.get("crunch_days") or sh.get("events")):
        typer.echo(f"shocks   {len(sh.get('market_gaps', []))} market gaps · {sh.get('halts', 0)} halts · "
                   f"{sh.get('crunch_days', 0)} liquidity-crunch days · {sh.get('corr_spike_days', 0)} crash-corr days"
                   + (f" · {len(sh['events'])} injected" if sh.get("events") else ""))
    sm = meta["per_symbol"][symbol]
    typer.echo(f"\n{symbol}: {sm['first_close']:.2f} -> {sm['last_close']:.2f}")
    typer.echo(f"{'Check':<22}{'Value':>10}  {'Target':<12}Status")
    for c in sm["realism"]["checks"]:
        typer.echo(f"{c['name']:<22}{_fmt_check(c):>10}  {c['target']:<12}", nl=False)
        typer.secho(c["status"], fg=_STATUS_COLOURS.get(c["status"]))
    typer.echo(f"\n{'Regime':<10}{'Share':>8}{'Episodes':>9}{'Mean length':>15}")
    from stm.generator.labels import table as regime_table

    for r in sorted(regime_table(sm.get("regimes") or meta.get("regimes")), key=lambda x: -x["share"]):
        name = r["name"].capitalize()
        typer.echo(f"{name:<10}{r['share'] * 100:>7.0f} %{r['episodes']:>9}{r['length']:>10.0f} {r['unit']}")


@market_app.command("new")
def market_new(
    preset: str = typer.Option("realistic", help="Market preset (see `stm market presets`)."),
    symbols: int = typer.Option(10, help="Number of symbols (an INDEX is always added)."),
    years: float = typer.Option(10, help="Length in years (252 trading days each)."),
    seed: int = typer.Option(42, help="Random seed; same settings + seed = same market."),
    timeframe: str = typer.Option("1Day", help="1Day, 1Hour, 15Min, 5Min or 1Min (intraday only for 1 year or less)."),
    start: str = typer.Option("2015-01-02", help="First trading day."),
    opt: list[str] = typer.Option([], "--opt", "-o",
                                  help="Process option name=value, e.g. vol_model=sv, jumps=false (repeatable)."),
    script: Optional[Path] = typer.Option(None, "--script", help="YAML list of segments: regime, days, overrides."),
    shock: list[str] = typer.Option([], "--shock",
                                    help="Inject a shock: type=gap|halt|liquidity|corr,day=N[,size=..,days=..,"
                                         "level=..,symbols=SYM01+SYM02] (repeatable)."),
    day: Optional[str] = typer.Option(None, "--day", help="Real intraweek / forex market: the (last) downloaded session "
                                                          "(YYYY-MM-DD)."),
    days: Optional[int] = typer.Option(None, "--days", help="Stocks: N intraweek sessions (1-5), 1Min bars."),
    hours: Optional[float] = typer.Option(None, "--hours", help="Forex: the first H hours of the session (up to 24)."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Generate a market and save it to db/markets/."""
    import yaml

    from stm.generator import MarketSpec, generate, storage

    store = _store(home)
    segs = ()
    if script is not None:
        try:
            data = yaml.safe_load(script.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            _fail(f"cannot read script: {exc}")
        if isinstance(data, dict):
            data = data.get("script")
        if not isinstance(data, list):
            _fail("script must be a YAML list of segments (or a mapping with a 'script' list)")
        segs = tuple(data)
    events = []
    for s in shock:
        ev = _parse_kv([x for x in s.split(",") if x], "--shock")
        events.append({k: (v if k in ("type", "symbols") else float(v)) for k, v in ev.items()})
    from stm.generator import ticks as gticks
    from stm.generator.universe import ONE_SESSION_YEARS
    from stm.marketdata import build as mdbuild

    real = mdbuild.is_real(preset)
    if preset.startswith("real-") and not real:
        _fail(mdbuild.unknown_preset(preset))
    if days is not None and not 1 <= days <= 5:
        _fail("--days must be 1 to 5")
    if hours is not None and not 0 < hours <= 24:
        _fail("--hours must be more than 0 and at most 24")
    fx = preset == "fx_majors" or (real and mdbuild.datasets()["presets"][preset].get("class") == "forex")
    if fx and hours is None:
        hours = 24.0
    if hours is not None and not fx:
        _fail("--hours applies to forex presets")
    if days is not None and fx:
        _fail("--days applies to stocks presets")
    if day and not real:
        _fail("--day applies to real-data presets (stm market new --preset real-us-stocks --days 2 --day D)")
    if real:
        if (days or fx) and not day:
            _fail("give --day (the last downloaded session)")
        try:
            market = mdbuild.build_market(store, preset, "1Min" if days or fx else timeframe, day=day if days or fx else None,
                                          days=days or 1, years=None if days or fx else years)
            if hours:
                gticks.crop_hours(market, hours)
        except (LookupError, ValueError) as exc:
            _fail(str(exc).strip("'\""))
        path = storage.save(store, market)
        _print_market(market.meta, market.symbols[0])
        typer.echo(f"\nsaved    {path}")
        return
    intra = bool(days or fx)
    if intra:
        timeframe = "1Min"
    spec = MarketSpec(preset=preset, symbols=min(symbols, 7) if fx else symbols,
                      years=(days or 1) * ONE_SESSION_YEARS if intra else years, seed=seed, timeframe=timeframe, start=start,
                      options=_parse_kv(opt, "--opt"), script=segs, shocks=tuple(events))
    try:
        spec.validate(store)
    except (ValueError, TypeError) as exc:
        _fail(str(exc))
    market = generate(spec, store)
    if intra:
        market.ticks, market.quotes = gticks.generate(market)
        market.meta["mode"] = "intraday"
        if hours:
            gticks.crop_hours(market, hours)
    path = storage.save(store, market)
    _print_market(market.meta, "SYM01" if "SYM01" in market.meta["symbols"] else market.symbols[1 if "INDEX" in market.symbols else 0])
    typer.echo(f"\nsaved    {path}")


@market_app.command("presets")
def market_presets(home: Optional[Path] = HomeOpt) -> None:
    """List market presets (built-in and custom from db/presets/)."""
    from stm.generator import scenarios

    store = _store(home)
    for name in scenarios.available(store):
        scen = scenarios.get(name, store)
        kind = "" if name in scenarios.PRESETS else "[custom] "
        typer.echo(f"{name:<20}{kind}{scen.description}")


@market_app.command("calibrate")
def market_calibrate(
    csv_path: Path = typer.Argument(..., help="Daily OHLCV CSV, or a folder of *.csv (index + stocks)."),
    name: str = typer.Option(..., "--name", "-n", help="Name of the new preset."),
    index: str = typer.Option("SPY", "--index", help="Folder mode: file stem of the index series."),
    pattern: str = typer.Option("*_1Day.csv", "--pattern", help="Folder mode: file pattern."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Fit a preset from real data (statistics only) and save it to db/presets/.

    A folder calibrates a whole universe: the index file for regimes / GARCH /
    tails / jumps, the other files for volatility, correlations, sectors and
    earnings gaps (moment-matched to the data)."""
    from stm.generator import calibrate, scenarios

    store = _store(home)
    try:
        if csv_path.is_dir():
            files = sorted(csv_path.glob(pattern))
            stem = lambda f: f.name[: -len(pattern) + 1] if pattern.startswith("*") else f.stem  # noqa: E731
            idx_file = next((f for f in files if stem(f) == index), None)
            if idx_file is None:
                _fail(f"index {index!r} not found among {len(files)} files matching {pattern}")
            stocks = {stem(f): calibrate.read_ohlcv(f) for f in files if f != idx_file}
            typer.echo(f"calibrating {index} + {len(stocks)} stocks ...")
            scen, rep = calibrate.calibrate_universe(calibrate.read_ohlcv(idx_file), stocks, name)
        else:
            df = calibrate.read_ohlcv(csv_path)
            scen, rep = calibrate.calibrate(df, name)
        path = scenarios.save_custom(store, scen)
    except (OSError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(f"{rep['bars']} bars ({rep['years']:.1f} y): GARCH a={rep['garch_alpha']:.3f} b={rep['garch_beta']:.3f}"
               f" · t dof {rep['dof']:.1f} · jumps/yr {rep['jumps_per_year']:.1f} · gap share {rep['gap_share']:.2f}"
               f" · range MR {rep['range_mr_strength']:.1f}")
    for k, v in rep["regimes"].items():
        rs = scen.regimes[k]
        typer.echo(f"  {k:<6} share {v['share'] * 100:5.1f} %  drift {rs.drift * 100:+6.1f} %  vol {rs.vol * 100:5.1f} %"
                   f"  mean length {rs.mean_len:6.1f} days")
    u = rep.get("universe")
    if u:
        typer.echo(f"  stocks {u['stocks']} · median vol {u['median_vol_pct']:.1f} % (index {u['index_vol_pct']:.1f} %)"
                   f" · corr {u['median_corr']:.2f} · beta {u['median_beta']:.2f} · earnings gap sd "
                   f"{u['earnings_sd'] * 100:.1f} % · regime deviation {u['regime_deviation']:.2f}")
    typer.echo(f"saved    {path}")
    typer.echo(f"use with `stm market new --preset {name}`")


@market_app.command("list")
def market_list(home: Optional[Path] = HomeOpt) -> None:
    """List saved markets, newest first."""
    from stm.generator import storage

    items = storage.list_saved(_store(home))
    if not items:
        typer.echo("no saved markets; create one with `stm market new`")
        return
    for m in items:
        typer.echo(f"{m['label']:<28}{m['years']:>5g}y  {m['symbols']:>3} sym  {m['timeframe']:<6} {m['id']}")


@market_app.command("show")
def market_show(
    market_id: str = typer.Argument(..., help="Market id (see `stm market list`)."),
    symbol: str = typer.Option("SYM01", "--symbol", "-s", help="Symbol or INDEX."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Show realism checks and regime stats of a saved market."""
    from stm.generator import storage
    from stm.workspace.store import StoreError

    try:
        meta = storage.load_meta(_store(home), market_id)
    except (storage.MarketNotFound, StoreError) as exc:
        _fail(str(exc))
    if symbol not in meta["per_symbol"]:
        _fail(f"symbol {symbol!r} not in market; symbols: {', '.join(meta['symbols'])}")
    _print_market(meta, symbol)


@market_app.command("export")
def market_export(
    market_id: str = typer.Argument(..., help="Market id (see `stm market list`)."),
    symbol: list[str] = typer.Option([], "--symbol", "-s", help="Symbol(s) to export (default: all + INDEX)."),
    csv: bool = typer.Option(True, "--csv", help="CSV format (the only export format)."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Export a market to exports/market/ as CSV."""
    from stm.generator import storage
    from stm.workspace.store import StoreError

    try:
        paths_out = storage.export_csv(_store(home), market_id, symbol or None)
    except (storage.MarketNotFound, StoreError) as exc:
        _fail(str(exc))
    for p in paths_out:
        typer.echo(f"wrote {p}")


def _data_run(home, symbols: list[str], **kw) -> None:
    from stm.marketdata import alpaca, build as mdbuild

    root = _store(home).market_data_dir
    try:
        failed = mdbuild.fetch(root, symbols, log=typer.echo, **kw)
    except alpaca.AlpacaFatal as exc:
        _fail(str(exc))
    except ValueError as exc:
        _fail(str(exc))
    if failed:
        _fail(f"failed: {', '.join(failed)}")


@data_app.command("fetch")
def data_fetch(
    symbols: Optional[str] = typer.Option(None, "--symbols", help="Comma-separated symbols, e.g. AAPL,SPY,MSFT."),
    preset: Optional[str] = typer.Option(None, "--preset", help="A real-data preset (all of its symbols)."),
    timeframes: str = typer.Option("1Day,1Min", help="1Day, 1Min or both."),
    years: float = typer.Option(3.0, help="Depth of the 1Min history in years (1Day goes as far back as the source)."),
    since: Optional[str] = typer.Option(None, help="First day of the 1Min history (overrides --years)."),
    until: Optional[str] = typer.Option(None, help="Last day to download (default: now)."),
    fine: bool = typer.Option(False, "--fine", help="Download trades (tick data) instead of bars: last --days trading "
                                                    "days, or --from / --to. Days already stored are skipped."),
    days: int = typer.Option(3, "--days", help="--fine: number of trading days (default 3)."),
    from_: Optional[str] = typer.Option(None, "--from", help="--fine: first day (with --to)."),
    to: Optional[str] = typer.Option(None, "--to", help="--fine: last day."),
    day: Optional[str] = typer.Option(None, "--day", help="--fine and forex: one session (YYYY-MM-DD)."),
    quotes: bool = typer.Option(False, "--quotes", help="--fine: also the NBBO quotes (last per second; a lot of data)."),
    source: Optional[str] = typer.Option(None, "--source", help="Forex ticks: ctrader (default) or dukascopy (opt-in, "
                                                                "personal use only; prints the terms once)."),
    demo: bool = typer.Option(False, "--demo", help="Forex / ctrader: use the demo server and account."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Download real market data into market_data/ (Alpaca keys: ALPACA_KEY and ALPACA_SECRET)."""
    from stm.marketdata import alpaca, build as mdbuild

    names = [s.strip() for s in (symbols or "").split(",") if s.strip()]
    if preset:
        if not mdbuild.is_real(preset):
            _fail(f"unknown real-data preset {preset!r}; see `stm data status`")
        p = mdbuild.datasets()["presets"][preset]
        names += [s for s in [*p["symbols"], p.get("benchmark")] if s and s not in names]
    if not names:
        _fail("give --symbols or --preset")
    from stm.generator.candles import FX_MAJORS

    if source or all(n in FX_MAJORS for n in names):
        from stm.marketdata import dukascopy, fxdata
        from stm.marketdata.ctrader import tokens

        src = source or "ctrader"
        if not day:
            _fail("forex ticks are downloaded per session: add --day YYYY-MM-DD")
        creds = tokens.load() if src == "ctrader" else None
        try:
            if creds is not None:
                tokens.require(creds, "client_id", "client_secret", "access_token", "refresh_token")
            r = fxdata.fetch_day(_store(home).market_data_dir, src, names, day, creds=creds, demo=demo,
                                 accepted=source == "dukascopy", log=typer.echo)
        except (tokens.CredentialsMissing, dukascopy.DukascopyRefused, ValueError, RuntimeError, OSError) as exc:
            _fail(str(exc))
        typer.echo(f"ticks {day}: {r['done']} pair(s) downloaded, {r['skipped']} already stored")
        if r["failed"]:
            _fail(f"failed: {', '.join(r['failed'])}")
        return
    if fine:
        try:
            r = mdbuild.fetch_fine(_store(home).market_data_dir, names, days, since=from_, until=to, log=typer.echo,
                                   progress=lambda s, d, i, n: typer.echo(f"Downloading {s} {d} ({i + 1} of {n})"),
                                   day_list=[day] if day else None, quotes=quotes)
        except (alpaca.AlpacaFatal, ValueError) as exc:
            _fail(str(exc))
        typer.echo(f"trades: {r['done']} symbol-days downloaded, {r['skipped']} already stored, "
                   f"{r['incomplete']} not finished yet")
        if quotes:
            typer.echo(f"quotes: {r['quotes']['done']} downloaded, {r['quotes']['skipped']} already stored, "
                       f"{r['quotes']['incomplete']} not finished yet")
        if r["failed"]:
            _fail(f"failed: {', '.join(r['failed'])}")
        return
    _data_run(home, names, timeframes=[t.strip() for t in timeframes.split(",") if t.strip()], years=years,
              since=since, until=until)


@data_app.command("top20")
def data_top20(
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the new top 20 only; datasets.yaml stays as it is."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Refresh the 20 stocks of real-us-stocks: largest US market caps (SEC EDGAR shares x latest Alpaca close)."""
    from stm.marketdata import alpaca, top20

    try:
        top20.run(alpaca.Client(*alpaca.get_keys(), log=typer.echo), dry_run, log=typer.echo)
    except (alpaca.AlpacaError, top20.Top20Error) as exc:
        _fail(str(exc))
    if not dry_run:
        typer.echo("datasets.yaml updated; run `stm data fetch --preset real-us-stocks` for the new symbols")


@data_app.command("delete")
def data_delete(
    fine: bool = typer.Option(False, "--fine", help="Delete trade (tick) data; required. Bar data is never touched."),
    symbols: Optional[str] = typer.Option(None, "--symbols", help="Comma-separated symbols."),
    all_: bool = typer.Option(False, "--all", help="Every symbol."),
    day: Optional[str] = typer.Option(None, "--day", help="Only this day."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Delete downloaded trade and quote data."""
    from stm.marketdata import store as mdstore

    if not fine:
        _fail("only tick data can be deleted: add --fine")
    names = [s.strip() for s in (symbols or "").split(",") if s.strip()]
    if not names and not all_:
        _fail("give --symbols or --all")
    root = _store(home).market_data_dir
    n = sum(mdstore.delete_trades(root, "alpaca", s, day) for s in names) if names else \
        mdstore.delete_trades(root, "alpaca", None, day)
    typer.echo(f"deleted {n} trade / quote file(s); bar data untouched")


@collect_app.command("depth")
def collect_depth(
    source: str = typer.Option("ctrader", "--source", help="Only ctrader."),
    symbols: str = typer.Option(..., "--symbols", help="Comma-separated forex pairs, e.g. EURUSD,GBPUSD."),
    demo: bool = typer.Option(False, "--demo", help="Use the demo server and account."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Record the cTrader order book (depth) of forex pairs until Ctrl+C. Credentials: CTRADER_* environment variables."""
    import asyncio

    from stm.marketdata.ctrader import client as ct, depth, tokens

    if source != "ctrader":
        _fail("the depth collector supports --source ctrader only")
    pairs = [x.strip().upper() for x in symbols.split(",") if x.strip()]
    creds = tokens.load()
    try:
        tokens.require(creds, "client_id", "client_secret", "access_token", "refresh_token")
        c = depth.Collector(_store(home).market_data_dir, pairs, creds, demo=demo, log=typer.echo)
        typer.echo("collecting depth; Ctrl+C stops and saves")
        asyncio.run(c.run())
    except KeyboardInterrupt:
        typer.echo("stopped; collected data saved")
    except (tokens.CredentialsMissing, depth.CollectorError, ct.CTraderError, OSError) as exc:
        _fail(str(exc))


@ctrader_app.command("login")
def ctrader_login(
    redirect_uri: Optional[str] = typer.Option(None, "--redirect-uri", help="The redirect URI registered for your app "
                                                                            "(or CTRADER_REDIRECT_URI)."),
) -> None:
    """Print the grant URL, then trade the pasted code for tokens (saved to the user-only token file)."""
    import os

    from stm.marketdata.ctrader import tokens

    creds = tokens.load()
    try:
        tokens.require(creds, "client_id", "client_secret")
    except tokens.CredentialsMissing as exc:
        _fail(str(exc))
    uri = redirect_uri or os.environ.get("CTRADER_REDIRECT_URI")
    if not uri:
        _fail("give --redirect-uri (or set CTRADER_REDIRECT_URI)")
    typer.echo("Open this address, log in, allow access, then copy the 'code' from the address you are sent to:\n")
    typer.echo(tokens.grant_url(creds["client_id"], uri))
    code = typer.prompt("\nCode", hide_input=True).strip()
    try:
        tokens.exchange_code(creds, code, uri)
    except (OSError, RuntimeError, ValueError) as exc:
        _fail(f"token exchange failed: {exc}")
    typer.echo(f"tokens saved to {tokens.token_path()}")


@data_app.command("calibrate")
def data_calibrate(
    preset: str = typer.Argument(..., help="A real-data preset, e.g. real-us-stocks (see `stm data status`)."),
    out: Optional[Path] = typer.Option(None, "--out", help="Write the preset YAML here (default: db/presets/); the "
                                       "shipped ones go to src/stm/defaults/presets/<name>.yaml."),
    report: Optional[Path] = typer.Option(None, "--report", help="Write the calibration report (JSON); default with "
                                          "--out: docs/calibration/<name>.json."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Fit the synthetic preset of an asset class from the downloaded daily data of a real-data preset."""
    import json

    import yaml

    from stm.generator import calibrate, scenarios
    from stm.workspace.fileio import clean

    store = _store(home)
    try:
        scen, rep, name = calibrate.calibrate_real(store.market_data_dir, preset)
        if out is None:
            path = scenarios.save_custom(store, scen)
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(yaml.safe_dump(scenarios.scenario_yaml(scen), sort_keys=False), encoding="utf-8")
            path = out
            report = report or Path("docs") / "calibration" / f"{name}.json"
        if report is not None:
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(json.dumps(clean(rep), indent=1), encoding="utf-8")
    except (OSError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(f"{name}: {rep['bars']} bars ({rep['years']:.1f} y) · GARCH a={scen.process.garch_alpha:.3f} "
               f"b={scen.process.garch_beta:.3f} · t dof {scen.process.dof:.1f}")
    typer.echo(f"saved    {path}" + (f"\nreport   {report}" if report else ""))


@data_app.command("update")
def data_update(home: Optional[Path] = HomeOpt) -> None:
    """Download the new bars of every stored symbol (a symbol is downloaded again in full after a split)."""
    from stm.marketdata import store as mdstore

    names = sorted({s for _, s in mdstore.scan(_store(home).market_data_dir)})
    if not names:
        _fail("nothing downloaded yet; run `stm data fetch --symbols ...`")
    _data_run(home, names, timeframes=["1Day", "1Min"], update=True)


@data_app.command("status")
def data_status(home: Optional[Path] = HomeOpt) -> None:
    """Coverage per symbol, tick data, then per real-data preset."""
    from stm.marketdata import build as mdbuild, store as mdstore

    root = _store(home).market_data_dir
    rows = mdbuild.status(root)
    typer.echo(f"{'Symbol':<9}{'Source':<10}{'Timeframe':<10}{'First':<12}{'Last':<12}{'Rows':>10}  Notes")
    for r in rows:
        for tf, v in sorted(r["timeframes"].items()):
            note = f"fallback M1 (volume 0): {', '.join(r['fallback_ranges'])}" if tf == "1Min" and r["fallback_ranges"] else ""
            typer.echo(f"{r['symbol']:<9}{r['source']:<10}{tf:<10}{v['first'][:10]:<12}{v['last'][:10]:<12}{v['rows']:>10,}  {note}")
    if not rows:
        typer.echo("(no data downloaded yet)")
    ticks = mdstore.trades_status(root)
    if ticks:
        typer.echo(f"\n{'Tick data':<10}{'Days':>5}  {'Range':<25}{'MB':>8}")
        for r in ticks:
            typer.echo(f"{r['symbol']:<10}{r['days']:>5}  {r['first'] + ' .. ' + r['last']:<25}{r['mb']:>8}")
    typer.echo(f"\n{'Preset':<18}{'Range':<25}{'Timeframes':<12}Missing")
    for name in mdbuild.datasets()["presets"]:
        c = mdbuild.coverage(root, name)
        rng = f"{c['first']} .. {c['last']}" if c["first"] else "not downloaded"
        typer.echo(f"{name:<18}{rng:<25}{','.join(c['timeframes']) or '-':<12}{','.join(c['missing']) or 'none'}")


def _parse_kv(items: list[str], what: str) -> dict[str, str]:
    out = {}
    for it in items:
        if "=" not in it:
            _fail(f"{what} must look like name=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


@app.command("run")
def run_cmd(
    strategy: str = typer.Argument(..., help="Strategy id, e.g. ma_cross (see `stm strategies`)."),
    market: str = typer.Option(..., "--market", "-m", help="Market id (see `stm market list`)."),
    param: list[str] = typer.Option([], "--param", "-p", help="Strategy parameter name=value (repeatable)."),
    profile: str = typer.Option("Normal", "--profile", help="Risk profile name or name@version (see `stm risk list`)."),
    sizing: Optional[str] = typer.Option(None, help="Override sizing method for this run."),
    risk: Optional[float] = typer.Option(None, help="Override risk per trade %."),
    commission: Optional[float] = typer.Option(None, help="Override commission %."),
    slippage: Optional[float] = typer.Option(None, help="Override slippage bps."),
    capital: Optional[float] = typer.Option(None, help="Starting capital (default: stm.toml account)."),
    shorts: bool = typer.Option(True, "--shorts/--no-shorts", help="Allow short selling (off = shadow trades)."),
    on_close: bool = typer.Option(False, "--on-close", help="process_orders_on_close (comparison only)."),
    symbol: list[str] = typer.Option([], "--symbol", "-s", help="Trade only these symbols (repeatable)."),
    save: bool = typer.Option(True, "--save/--no-save", help="Save the run to db/runs and the run log."),
    baseline: bool = typer.Option(True, "--baseline/--no-baseline", help="Compare against random entry."),
    open_report: bool = typer.Option(False, "--open", help="Open the HTML report after the run."),
    notes: str = typer.Option("", "--notes", help="Note for the run log."),
    intrabar: bool = typer.Option(False, "--intrabar/--no-intrabar", help="Decide on the forming bar (sub-bar replay)."),
    instrument: str = typer.Option("shares", "--instrument", help="Cost model: shares | cfd (forex markets use fx)."),
    decision_mode: str = typer.Option("per_second", "--decision-mode", help="per_second or fast (tick data days only)."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Backtest a strategy on a saved market, save it and print the summary.

    STRATEGY: id, id@preset, id@version, or several joined with + (one shared account)."""
    import time as _time

    from stm.generator import storage
    from stm.strategies.params import ParamError
    from stm.workspace import runs as runstore
    from stm.workspace.store import StoreError

    cfg = _load(home)
    store = _store(home)
    overrides = {k: v for k, v in {"sizing_method": sizing, "risk_per_trade": risk,
                                   "commission": commission, "slippage": slippage}.items() if v is not None}
    t0 = _time.perf_counter()
    try:
        execute = runstore.prepare_backtest(
            store, cfg, strategy=strategy, market_id=market, params=_parse_kv(param, "--param"), profile=profile,
            overrides=overrides, capital=capital, shorts=shorts, on_close=on_close, symbols=symbol or None,
            baseline=baseline, save=save, notes=notes,
            intrabar=intrabar, decision_mode=decision_mode, instrument=instrument)
        o = execute()
    except (ValueError, LookupError, ParamError, storage.MarketNotFound, StoreError) as exc:
        _fail(str(exc))
    dt = _time.perf_counter() - t0
    res, mkt, prof, applied, summary = o.res, o.mkt, o.prof, o.applied, o.summary
    s = res.summary()
    mod = f" (modified: {', '.join(f'{k}={v}' for k, v in applied.items())})" if applied else ""
    typer.echo(f"strategy  {res.strategy}  {res.params}")
    typer.echo(f"market    {res.market_id}  ({len(res.symbols)} symbols, {len(res.equity):,} bars)")
    typer.echo(f"risk      {prof.label}{mod} · {prof.rules_on} of {prof.rules_total} rules on")
    typer.echo(f"net profit {s['net_profit']:+,.2f} {cfg.currency}  ({s['return_pct']:+.2f} %)   "
               f"max DD {s['max_drawdown_pct']:.2f} %")
    typer.echo(f"trades     {s['trades']}   win rate {s['win_rate_pct']:.1f} %   "
               f"fees {res.config['fees_paid']:,.2f}   blocked {s['blocked']}   shrunk {s['shrunk']}"
               + (f"   shadow {s['shadow_trades']}" if s["shadow_trades"] else ""))
    if len(res.risk_log):
        top = res.risk_log.groupby(["action", "rule"]).size().sort_values(ascending=False).head(5)
        typer.echo("risk log   " + " · ".join(f"{a} {r}: {n}" for (a, r), n in top.items()))
    if len(res.halts):
        typer.echo(f"halts      {len(res.halts)} (first: {res.halts.iloc[0]['reason']})")
    for note in res.notes:
        typer.secho(f"note       {note}", fg=typer.colors.YELLOW)
    typer.echo(f"time       {dt:.2f} s")
    k, b = summary["kpi"], summary["benchmarks"]
    typer.echo(f"CAGR       {_n(k['cagr_pct'])} %   Sharpe {_n(k['sharpe'])}   "
               f"buy & hold {_n(b['buy_hold_return_pct'])} %"
               + (f"   random entry {_n(b['random_entry']['return_pct'])} %" if b["random_entry"] else ""))
    if save:
        path = runstore.run_dir(store, o.run_id) / "report.html"
        typer.echo(f"saved      {o.run_id}  {path}")
    elif open_report:
        import tempfile

        from stm.analytics.report import render
        path = Path(tempfile.gettempdir()) / "stm_report.html"
        path.write_text(render(res, summary, mkt, ""), encoding="utf-8")
    if open_report:
        _open(path)


def _n(v, d: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{d}f}"


def _open(path: Path) -> None:
    import webbrowser

    webbrowser.open(path.resolve().as_uri())


runs_app = typer.Typer(no_args_is_help=True, help="Run log: list, show, export.")
app.add_typer(runs_app, name="runs")


@runs_app.command("list")
def runs_list(
    text_filter: str = typer.Option("", "--filter", "-f", help="Only rows containing this text."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Show the run log."""
    from stm.workspace import runs as runstore

    rows = runstore.list_runs(_store(home), text_filter)
    if not rows:
        typer.echo("no runs yet; start one with `stm run`")
        return
    typer.echo(f"{'Run':<8}{'Strategy':<24}{'Market':<22}{'CAGR':>8}{'Max DD':>9}{'Sharpe':>8}{'Trades':>8}"
               f"  {'Verdict':<10}Export")
    for r in rows:
        typer.echo(f"{r['run_id']:<8}{r['strategy'][:23]:<24}{r['market'][:21]:<22}{r['cagr']:>8}{r['max_dd']:>9}"
                   f"{r['sharpe']:>8}{r['trades']:>8}  {r['verdict']:<10}{r['export_status']}")


@runs_app.command("show")
def runs_show(run_id: str = typer.Argument(...), home: Optional[Path] = HomeOpt) -> None:
    """Print a run's summary."""
    from stm.workspace import runs as runstore

    try:
        s = runstore.load_summary(_store(home), run_id)
    except runstore.RunNotFound as exc:
        _fail(str(exc))
    k, rm, b = s["kpi"], s["risk_metrics"], s["benchmarks"]
    typer.echo(f"{run_id}  {s['meta']['strategy']}  on {s['meta']['market_id']}  risk {s['meta']['profile']}")
    typer.echo(f"net profit {k['net_profit']:+,.2f} ({k['net_profit_pct']:+.2f} %)  CAGR {_n(k['cagr_pct'])} %  "
               f"max DD {_n(k['max_drawdown_pct'])} %  Sharpe {_n(k['sharpe'])}  trades {k['trades']}  "
               f"win rate {_n(k['win_rate_pct'], 1)} %")
    typer.echo(f"Calmar {_n(rm['calmar'])}  Ulcer {_n(rm['ulcer'], 1)}  CVaR95 {_n(rm['cvar95_pct'])} %  "
               f"longest DD {rm['longest_dd_bars']} bars  risk of ruin {_n(rm['risk_of_ruin_pct'], 1)} %  "
               f"heat {_n(rm['avg_heat_pct'], 1)} / {_n(rm['max_heat_pct'], 1)} %  blocked {rm['blocked']}")
    typer.echo(f"buy & hold {_n(b['buy_hold_return_pct'])} %  edge {_n(b['edge_vs_buy_hold_pct'])} %"
               + (f"  random entry {_n(b['random_entry']['return_pct'])} %  edge {_n(b['edge_vs_random_pct'])} %"
                  if b["random_entry"] else ""))


@runs_app.command("export")
def runs_export(run_id: str = typer.Argument(...), home: Optional[Path] = HomeOpt) -> None:
    """Copy a run's files to exports/runs/<run_id>/."""
    from stm.workspace import runs as runstore

    try:
        typer.echo(f"wrote {runstore.export_run(_store(home), run_id)}")
    except runstore.RunNotFound as exc:
        _fail(str(exc))


@runs_app.command("export-log")
def runs_export_log(
    text_filter: str = typer.Option("", "--filter", "-f", help="Only rows containing this text."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Export the run log as CSV to exports/runs/."""
    from stm.workspace import runs as runstore

    typer.echo(f"wrote {runstore.export_log(_store(home), text_filter)}")


@app.command("compare")
def compare_cmd(run_ids: list[str] = typer.Argument(..., help="Two or more run ids, e.g. r-0001 r-0002."),
                open_report: bool = typer.Option(False, "--open"), home: Optional[Path] = HomeOpt) -> None:
    """Comparison report of saved runs (side by side, equity overlay, parameter / profile differences)."""
    from stm.analytics import compare as cmp
    from stm.workspace.runs import RunNotFound

    try:
        path = cmp.write(_store(home), run_ids)
    except (ValueError, RunNotFound) as exc:
        _fail(str(exc))
    typer.echo(f"wrote {path}")
    if open_report:
        _open(path)


@app.command("report")
def report_cmd(
    run_id: str = typer.Argument(...),
    open_report: bool = typer.Option(False, "--open", help="Open in the default browser."),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Show (and optionally open) the HTML report of a run."""
    from stm.workspace import runs as runstore

    try:
        path = runstore.run_dir(_store(home), run_id) / "report.html"
    except runstore.RunNotFound as exc:
        _fail(str(exc))
    if not path.is_file():
        _fail(f"run {run_id} has no report.html")
    typer.echo(str(path))
    if open_report:
        _open(path)


@app.command("strategies")
def strategies_cmd(home: Optional[Path] = HomeOpt) -> None:
    """List strategies: your own (db/strategies) and the built-in library by family."""
    from stm.strategies import registry

    items = registry.available(_store(home))
    mine = [i for i in items if i["source"] == "mine"]
    typer.echo("Mine")
    for i in mine or [{"id": "(none yet: stm strategy new <id>)", "version": "", "description": ""}]:
        typer.echo(f"  {i['id']:<26}{i['version']:<6}{i['description'][:90]}")
    fam = None
    for i in items:
        if i["source"] != "library":
            continue
        if i["family"] != fam:
            fam = i["family"]
            typer.echo(f"Library · {fam.replace('_', ' ')}")
        typer.echo(f"  {i['id']:<26}{i['version']:<6}{i['description'][:90]}")


@app.command("params")
def params_cmd(strategy: str = typer.Argument(..., help="Strategy (id, id@preset, id@version)."),
               home: Optional[Path] = HomeOpt) -> None:
    """List a strategy's parameters: spec, current value and presets."""
    from stm.strategies import registry, userstore

    store = _store(home)
    try:
        cls, values, label = registry.values_for(strategy, store)
    except (ValueError, LookupError) as exc:
        _fail(str(exc))
    typer.echo(f"{label}  ({cls.family})  {cls.description}")
    for p in cls.param_specs():
        d = p.to_dict()
        rng = ""
        if d.get("options"):
            rng = "options " + "/".join(map(str, d["options"]))
        elif d.get("min") is not None or d.get("max") is not None:
            rng = f"{d.get('min')}..{d.get('max')}" + (f" step {d['step']}" if d.get("step") else "")
        cur = values.get(p.name, d["default"])
        typer.echo(f"  {p.name:<14}{d['type']:<7}{cur!s:<10}(default {d['default']!s:<8}) {rng:<24}{d['label']}")
    if cls.constraints:
        typer.echo("constraints: " + ", ".join(cls.constraints))
    base = strategy.split("@", 1)[0].split("+")[0]
    presets = userstore.list_presets(store, base)
    typer.echo("presets: " + (", ".join(f"{base}@{x}" for x in presets) if presets else "none"))


strategy_app = typer.Typer(no_args_is_help=True, help="Create, inspect, validate and version strategies.")
preset_app = typer.Typer(no_args_is_help=True, help="Saved parameter presets (id@label).")
app.add_typer(strategy_app, name="strategy")
app.add_typer(preset_app, name="preset")


def _print_report(rep) -> None:
    marks = {"ok": ("✓", typer.colors.GREEN), "warn": ("!", typer.colors.YELLOW), "error": ("✗", typer.colors.RED)}
    for status, text in rep.lines:
        m, col = marks.get(status, ("·", None))
        typer.secho(f"{m} {text}", fg=col)
    typer.echo(f"({rep.seconds:.1f} s)")


@strategy_app.command("new")
def strategy_new(sid: str = typer.Argument(..., help="New strategy id (lower_case)."),
                 yaml_dsl: bool = typer.Option(False, "--yaml", help="YAML rule DSL instead of Python."),
                 copy_from: Optional[str] = typer.Option(None, "--from", help="Copy params of a library strategy as a start."),
                 home: Optional[Path] = HomeOpt) -> None:
    """Create db/strategies/<id>/ from a template."""
    from stm.strategies import userstore

    store = _store(home)
    try:
        path = userstore.create(store, sid, kind_="yaml" if yaml_dsl else "python")
        if copy_from:
            from stm.strategies import registry
            cls = registry.get_class(copy_from, store)
            typer.echo(f"note: --from copies only the parameter list idea; library code stays read-only ({cls.id})")
    except (ValueError, LookupError) as exc:
        _fail(str(exc))
    typer.echo(f"created {path}")


@strategy_app.command("show")
def strategy_show(name: str = typer.Argument(...),
                  file: str = typer.Option("", "--file", help="strategy.py | strategy.yaml | params.yaml"),
                  home: Optional[Path] = HomeOpt) -> None:
    """Print a strategy's code (user strategies) or description (library)."""
    import inspect as _inspect

    from stm.strategies import registry, userstore

    store = _store(home)
    base = name.split("@", 1)[0]
    try:
        if userstore.kind(store, base):
            f = file or userstore.code_file(store, base).name
            typer.echo(userstore.read_file(store, base, f))
        else:
            cls = registry.get_class(name, store)
            typer.echo(f"# library strategy {cls.id}@{cls.version} (read-only)\n")
            typer.echo(_inspect.getsource(cls))
    except (ValueError, LookupError, OSError, TypeError) as exc:
        _fail(str(exc))


@strategy_app.command("validate")
def strategy_validate(name: str = typer.Argument(...),
                      param: list[str] = typer.Option([], "--param", "-p"),
                      home: Optional[Path] = HomeOpt) -> None:
    """Params, constraints, warmup, a test run and lint (user code runs in a separate process)."""
    from stm.strategies import userstore, validate as val

    store = _store(home)
    params = _parse_kv(param, "--param") or None
    if userstore.kind(store, name.split("@", 1)[0].split("+")[0]) if _plain_id(name) else False:
        rep = val.run_isolated("validate", name, str(_load(home).root), params)
    else:
        rep = val.validate(name, store, params)
    _print_report(rep)
    if not rep.ok:
        raise typer.Exit(1)


@strategy_app.command("probe")
def strategy_probe(name: str = typer.Argument(...),
                   param: list[str] = typer.Option([], "--param", "-p"),
                   home: Optional[Path] = HomeOpt) -> None:
    """Lookahead probe: decisions up to t must not change when bars after t are altered."""
    from stm.strategies import userstore, validate as val

    store = _store(home)
    params = _parse_kv(param, "--param") or None
    if userstore.kind(store, name.split("@", 1)[0].split("+")[0]) if _plain_id(name) else False:
        rep = val.run_isolated("probe", name, str(_load(home).root), params, timeout=300)
    else:
        rep = val.lookahead_probe(name, store, params)
    _print_report(rep)
    if not rep.ok:
        raise typer.Exit(1)


def _plain_id(name: str) -> bool:
    import re as _re
    return bool(_re.match(r"^[A-Za-z0-9][A-Za-z0-9_.@-]*$", name.split("+")[0]))


@strategy_app.command("export")
def strategy_export(sid: str = typer.Argument(..., help="Strategy id (user or library)."),
                    fmt: str = typer.Option("zip", "--format", help="zip (Python package, read by Perun) or bundle (.stm.json)."),
                    preset: Optional[str] = typer.Option(None, "--preset", help="Freeze a saved preset instead of the current params."),
                    risk: bool = typer.Option(True, "--risk/--no-risk", help="Include the risk profile."),
                    profile: str = typer.Option("Normal", "--profile"),
                    timeframe: Optional[str] = typer.Option(None, "--timeframe", help="Bot bar size: 1Day, 1Hour, 15Min, 5Min or 1Min (default: the strategy's latest run, else 1Day)."),
                    report: bool = typer.Option(True, "--report/--no-report", help="Attach the latest robustness report."),
                    run_log: bool = typer.Option(False, "--run-log", help="Include the strategy's run-log rows."),
                    home: Optional[Path] = HomeOpt) -> None:
    """Export a strategy for the paper-trading integration (exports/strategy/)."""
    from stm.workspace import export as ex

    opts = ex.ExportOptions(format=fmt, preset=preset, include_risk=risk, include_report=report,
                            include_run_log=run_log, profile=profile, timeframe=timeframe)
    try:
        path = ex.export(_store(home), sid, opts)
    except (ex.ExportError, ValueError, LookupError) as exc:
        _fail(str(exc))
    typer.echo(f"wrote {path}")


@strategy_app.command("import")
def strategy_import(file: Path = typer.Argument(..., help=".stm.json bundle or .zip package."),
                    new_id: Optional[str] = typer.Option(None, "--as", help="Import under a new id."),
                    home: Optional[Path] = HomeOpt) -> None:
    """Import an exported strategy into your strategies (frozen values become preset @imported)."""
    from stm.workspace import export as ex

    try:
        sid = ex.import_bundle(_store(home), file, new_id)
    except (ex.ExportError, ValueError, LookupError, OSError) as exc:
        _fail(str(exc))
    typer.echo(f"imported {sid} (frozen values: {sid}@imported)")


@strategy_app.command("verify")
def strategy_verify(file: Path = typer.Argument(..., help=".stm.json bundle or .zip package."),
                    home: Optional[Path] = HomeOpt) -> None:
    """Reload an export and re-run its reference backtest; it must reproduce the recorded result."""
    from stm.workspace import export as ex

    try:
        r = ex.verify(_store(home), file)
    except (ex.ExportError, ValueError, LookupError, OSError) as exc:
        _fail(str(exc))
    if r["ok"]:
        typer.secho(f"✓ {r['strategy']} ({r['kind']}) reproduces the reference backtest: {r['got']}", fg=typer.colors.GREEN)
    else:
        typer.secho(f"✗ {r['strategy']} ({r['kind']}) differs: {r['differences']}", fg=typer.colors.RED)
        raise typer.Exit(1)


@strategy_app.command("history")
def strategy_history(sid: str = typer.Argument(...), home: Optional[Path] = HomeOpt) -> None:
    """Saved versions and the changelog of a user strategy."""
    from stm.strategies import userstore

    store = _store(home)
    try:
        versions = userstore.history(store, sid)
        log = (userstore.sdir(store, sid) / "CHANGELOG.md")
    except (ValueError, LookupError) as exc:
        _fail(str(exc))
    typer.echo("versions: " + (", ".join(versions) or "none"))
    if log.is_file():
        typer.echo(log.read_text(encoding="utf-8").rstrip())


@strategy_app.command("save")
def strategy_save(sid: str = typer.Argument(...),
                  source: Path = typer.Argument(..., help="File with the new content."),
                  file: str = typer.Option("", "--file", help="Target: strategy.py | strategy.yaml | params.yaml"),
                  message: str = typer.Option("", "--message", "-m"),
                  home: Optional[Path] = HomeOpt) -> None:
    """Save new content for a strategy file (code saves bump the version; the old one stays in history)."""
    from stm.strategies import userstore

    store = _store(home)
    try:
        target = file or userstore.code_file(store, sid).name
        version = userstore.save_file(store, sid, target, source.read_text(encoding="utf-8"), message=message)
    except (ValueError, LookupError, OSError) as exc:
        _fail(str(exc))
    typer.echo(f"saved {sid}/{target} · version {version}")


@strategy_app.command("restore")
def strategy_restore(sid: str = typer.Argument(...), version: str = typer.Argument(...),
                     home: Optional[Path] = HomeOpt) -> None:
    """Make an old version current again (saved as a new version)."""
    from stm.strategies import userstore

    try:
        v = userstore.restore(_store(home), sid, version)
    except (ValueError, LookupError) as exc:
        _fail(str(exc))
    typer.echo(f"restored {version} as version {v}")


@preset_app.command("save")
def preset_save(strategy: str = typer.Argument(...), label: str = typer.Argument(...),
                param: list[str] = typer.Option([], "--param", "-p"), home: Optional[Path] = HomeOpt) -> None:
    """Save parameter values as <strategy>@<label>."""
    from stm.strategies import registry, userstore
    from stm.strategies.params import ParamError

    store = _store(home)
    try:
        cls = registry.get_class(strategy, store)
        path = userstore.save_preset(store, strategy.split("@", 1)[0], label, _parse_kv(param, "--param"), cls)
    except (ValueError, LookupError, ParamError) as exc:
        _fail(str(exc))
    typer.echo(f"saved {strategy.split('@', 1)[0]}@{label}  {path}")


@preset_app.command("list")
def preset_list(strategy: str = typer.Argument(...), home: Optional[Path] = HomeOpt) -> None:
    """List presets of a strategy."""
    from stm.strategies import userstore

    store = _store(home)
    base = strategy.split("@", 1)[0]
    for label in userstore.list_presets(store, base):
        vals = userstore.load_preset(store, base, label)
        typer.echo(f"{base}@{label:<16}" + ", ".join(f"{k}={v}" for k, v in vals.items()))


@preset_app.command("delete")
def preset_delete(strategy: str = typer.Argument(...), label: str = typer.Argument(...),
                  home: Optional[Path] = HomeOpt) -> None:
    """Delete a preset."""
    from stm.strategies import userstore

    try:
        userstore.delete_preset(_store(home), strategy.split("@", 1)[0], label)
    except (ValueError, LookupError) as exc:
        _fail(str(exc))
    typer.echo(f"deleted {strategy.split('@', 1)[0]}@{label}")


@app.command("_worker", hidden=True)
def worker_cmd(kind: str = typer.Argument(...), name: str = typer.Argument(...),
               params: str = typer.Option("", "--params"), home: Optional[Path] = HomeOpt) -> None:
    """Internal: run validate / probe in an isolated process and print a JSON report."""
    import json as _json

    from stm.strategies import validate as val

    store = _store(home)
    p = _json.loads(params) if params else None
    rep = val.validate(name, store, p) if kind == "validate" else val.lookahead_probe(name, store, p)
    typer.echo(_json.dumps(rep.to_dict()))


# ---------------------------------------------------------------------------------------------
# risk profiles

risk_app = typer.Typer(no_args_is_help=True, help="Risk profiles (versioned): list, show, set, duplicate, reset.")
app.add_typer(risk_app, name="risk")


@risk_app.command("list")
def risk_list(home: Optional[Path] = HomeOpt) -> None:
    """Risk profiles with version and active rule count."""
    from stm.engine.risk import store as rstore

    for p in rstore.list_profiles(_store(home)):
        tag = " (built-in)" if p["builtin"] and not p["modified"] else " (built-in, modified)" if p["modified"] else ""
        typer.echo(f"{p['label']:<24}{p['rules_on']:>3} of {p['rules_total']} rules on{tag}")


@risk_app.command("show")
def risk_show(name: str = typer.Argument("Normal"), home: Optional[Path] = HomeOpt) -> None:
    """All rules of a profile, grouped as on the Risk management screen."""
    from stm.engine.risk import store as rstore
    from stm.engine.risk.profile import GROUPS, RULES

    try:
        prof = rstore.load(_store(home), name)
    except (LookupError, ValueError) as exc:
        _fail(str(exc))
    typer.echo(f"Risk management · {prof.label} · {prof.rules_on} of {prof.rules_total} rules on")
    for gkey, glabel in GROUPS:
        rules = [r for r in RULES if r.group == gkey]
        on = sum(prof.on(r.key) for r in rules)
        typer.echo(f"\n{glabel.upper()}  ({on} of {len(rules)} on)")
        for r in rules:
            vals = {k: v for k, v in prof.rules[r.key].items() if k != "on"}
            mark = "on " if prof.on(r.key) else "off"
            typer.echo(f"  [{mark}] {r.key:<20}" + ", ".join(f"{k}={v}" for k, v in vals.items()))


@risk_app.command("set")
def risk_set(name: str = typer.Argument(...),
             change: list[str] = typer.Option(..., "--set", "-s", help="rule.setting=value, e.g. max_heat.pct=4 or cooldown.on=true"),
             message: str = typer.Option("", "--message", "-m"), home: Optional[Path] = HomeOpt) -> None:
    """Change rules and save a new profile version."""
    from stm.engine.risk import store as rstore
    from stm.strategies.params import ParamError

    try:
        prof, lines = rstore.set_rules(_store(home), name, _parse_kv(change, "--set"), message=message)
    except (LookupError, ValueError, ParamError) as exc:
        _fail(str(exc))
    if not lines:
        typer.echo("no change")
        return
    for line in lines:
        typer.echo(f"  {line}")
    typer.echo(f"saved {prof.label}")


@risk_app.command("duplicate")
def risk_duplicate(source: str = typer.Argument(...), new_name: str = typer.Argument(...),
                   home: Optional[Path] = HomeOpt) -> None:
    """Copy a profile under a new name."""
    from stm.engine.risk import store as rstore
    from stm.strategies.params import ParamError

    try:
        prof = rstore.duplicate(_store(home), source, new_name)
    except (LookupError, ValueError, ParamError) as exc:
        _fail(str(exc))
    typer.echo(f"created {prof.label}")


@risk_app.command("reset")
def risk_reset(name: str = typer.Argument(...), home: Optional[Path] = HomeOpt) -> None:
    """Delete the saved copy of a profile (built-ins return to version 1.0)."""
    from stm.engine.risk import store as rstore

    try:
        rstore.reset(_store(home), name)
    except LookupError as exc:
        _fail(str(exc))
    typer.echo(f"reset {name}")


@risk_app.command("history")
def risk_history(name: str = typer.Argument(...), home: Optional[Path] = HomeOpt) -> None:
    """Saved versions of a profile."""
    from stm.engine.risk import store as rstore

    typer.echo(", ".join(rstore.history(_store(home), name)) or "none")


# ---------------------------------------------------------------------------------------------
# robustness

def _suite_input(home, strategy, param, market, preset, symbols, years, seed, markets, profile, workers, mc_limit,
                 quiet=False):
    from stm.engine.risk import store as rstore
    from stm.generator import storage
    from stm.robustness.context import SuiteInput
    from stm.strategies import registry

    cfg = _load(home)
    store = _store(home)
    params = _parse_kv(param, "--param")
    try:
        registry.create(strategy, params or None, store)
        prof = rstore.load(store, profile)
    except (ValueError, LookupError) as exc:
        _fail(str(exc))
    if market:
        try:
            meta = storage.load_meta(store, market)
        except (storage.MarketNotFound, ValueError) as exc:
            _fail(str(exc))
        dev = {"market_id": market}
        ms = meta["spec"]
        spec = {k: ms[k] for k in ("preset", "symbols", "years", "timeframe", "start") if k in ms}
        if ms.get("options"):
            spec["options"] = ms["options"]
    else:
        spec = {"preset": preset, "symbols": symbols, "years": years}
        dev = {**spec, "seed": seed}
    if preset and market:
        spec["preset"] = preset
    last = {"label": None}

    import sys as _sys
    tty = _sys.stdout.isatty()

    def progress(label, i, n):
        if quiet or not tty:
            return
        if label != last["label"]:
            last["label"] = label
        typer.echo(f"\r    {label}: {i}/{n}", nl=(i == n))

    return SuiteInput(home=str(cfg.root), store=store, strategy=strategy, params=params, profile=prof, dev_market=dev,
                      spec=spec, n_markets=markets, workers=workers, config={"capital": cfg.starting_capital},
                      mc_dd_limit=mc_limit, progress=progress)


_STATUS_COL = {"Pass": typer.colors.GREEN, "Watch": typer.colors.YELLOW, "Fail": typer.colors.RED}
_VERDICT_COL = {"Robust": typer.colors.GREEN, "Promising": typer.colors.YELLOW, "Rejected": typer.colors.RED}


@app.command("robust")
def robust_cmd(
    strategy: str = typer.Argument(..., help="Strategy (id, id@preset, a+b)."),
    param: list[str] = typer.Option([], "--param", "-p"),
    market: Optional[str] = typer.Option(None, "--market", "-m", help="Development market id (default: generated)."),
    preset: Optional[str] = typer.Option(None, "--preset", help="Preset for generated test markets (default realistic)."),
    symbols: int = typer.Option(10), years: float = typer.Option(10), seed: int = typer.Option(42),
    markets: int = typer.Option(20, "--markets", "--universes", help="Markets for the multiverse."),
    tests: str = typer.Option("default", "--tests", help="default | all | comma list: "
                              "multiverse,null,lookahead,sweep,walkforward,montecarlo,costs,stats,risk_sweep,"
                              "adversarial,period_split,scenarios,noise"),
    profile: str = typer.Option("Normal", "--profile"),
    workers: Optional[int] = typer.Option(None, "--workers", help="Parallel worker processes (default: CPU count, max 8)."),
    mc_limit: float = typer.Option(15.0, "--mc-limit", help="Max acceptable 95th-pct Monte Carlo drawdown %."),
    save: bool = typer.Option(True, "--save/--no-save"),
    open_report: bool = typer.Option(False, "--open"),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Run the robustness suite and print the scorecard and verdict."""
    from stm.robustness import report, suite

    try:
        keys = suite.parse_tests(tests)
    except ValueError as exc:
        _fail(str(exc))
    si = _suite_input(home, strategy, param, market, preset or "realistic", symbols, years, seed, markets, profile,
                      workers, mc_limit)
    typer.echo(f"robustness · {strategy} · {len(keys)} tests · risk {si.profile.label}")
    summary = suite.run_suite(si, keys, log=lambda m: typer.echo(m))
    _print_scorecard(summary)
    if save:
        html = report.render(summary)
        rb = suite.save(si.store, summary, html)
        path = si.store.db_dir / "robustness" / rb / "report.html"
        typer.echo(f"saved    {rb}  {path}")
        if open_report:
            _open(path)


def _print_scorecard(summary: dict) -> None:
    typer.echo("")
    for r in summary["results"]:
        typer.echo(f"{r['name']:<20}", nl=False)
        typer.secho(f"{r['status']:<6}", fg=_STATUS_COL.get(r["status"]), nl=False)
        typer.echo(f" {r['result']}")
    v = summary["verdict"]
    typer.echo("")
    typer.secho(f"{v['verdict']}", fg=_VERDICT_COL.get(v["verdict"]), bold=True, nl=False)
    typer.echo(f"  {v['reason']}  ({v['pass']} pass · {v['watch']} watch · {v['fail']} fail)")


@app.command("sweep")
def sweep_cmd(
    strategy: str = typer.Argument(...),
    market: Optional[str] = typer.Option(None, "--market", "-m"),
    rng: list[str] = typer.Option([], "--range", "-r", help="name=lo:hi:step (repeatable)"),
    param: list[str] = typer.Option([], "--param", "-p", help="fixed params"),
    metric: str = typer.Option("sharpe", "--metric", help="sharpe | calmar | cagr_pct | return_pct"),
    max_combos: int = typer.Option(60, "--max-combos"),
    workers: Optional[int] = typer.Option(None, "--workers"),
    home: Optional[Path] = HomeOpt,
) -> None:
    """Grid sweep over parameter ranges with a stability score."""
    from stm.robustness import sweep as sw
    from stm.robustness.common import record_trials
    from stm.strategies import registry

    si = _suite_input(home, strategy, param, market, "realistic", 10, 10, 42, 1, "Normal", workers, 15.0)
    ranges = {k: v for k, v in _parse_kv(rng, "--range").items()}
    cls = registry.get_class(strategy.split("+")[0], si.store)
    names, combos = sw.build_grid(cls, ranges or None, si.params, max_combos, only=list(ranges) or None)
    if not names:
        _fail("nothing to sweep: give --range name=lo:hi:step")
    rows = sw.run_grid(si, combos)
    record_trials(si.store, strategy, len(rows), "sweep")
    score, best = sw.stability(rows, names, metric)
    ok = sorted([r for r in rows if r["ok"] and r.get(metric) is not None], key=lambda r: -r[metric])
    typer.echo(f"{'  '.join(f'{n:>8}' for n in names)}  {metric:>9}  {'CAGR %':>8}  {'max DD %':>8}  trades")
    for r in ok[:25]:
        vals = "  ".join(f"{r['params'][n]!s:>8}" for n in names)
        typer.echo(f"{vals}  {r[metric]:>9.3f}  {r['cagr_pct'] or 0:>8.2f}  {r['max_dd_pct']:>8.2f}  {r['trades']}")
    if best:
        typer.echo(f"\nbest {', '.join(f'{n}={best['params'][n]}' for n in names)} · stability {score * 100:.0f} % of "
                   f"neighbours within 20 % ({'plateau' if score >= 0.6 else 'peak' if score < 0.3 else 'partial plateau'})")


vault_app = typer.Typer(no_args_is_help=True, help="Holdout vault: locked market seeds for the final verdict.")
app.add_typer(vault_app, name="vault")


@vault_app.command("init")
def vault_init(preset: str = typer.Option("realistic"), seeds: int = typer.Option(20),
               symbols: int = typer.Option(10), years: float = typer.Option(10),
               home: Optional[Path] = HomeOpt) -> None:
    """Lock a set of random market seeds for a preset (once; they can't be replaced)."""
    from stm.robustness import vault

    try:
        st = vault.init(_store(home), preset=preset, seeds=seeds, symbols=symbols, years=years)
    except ValueError as exc:
        _fail(str(exc))
    v = st["vaults"][preset]
    typer.echo(f"vault for {preset}: {v['seeds']} locked seeds ({v['symbols']} symbols, {v['years']:g} y). "
               "Seeds are not shown; open the vault only for a final verdict.")


@vault_app.command("status")
def vault_status(home: Optional[Path] = HomeOpt) -> None:
    """Vaults and how often each strategy family opened them."""
    from stm.robustness import vault

    st = vault.status(_store(home))
    if not st["vaults"]:
        typer.echo("no vault yet: stm vault init")
    for preset, v in st["vaults"].items():
        typer.echo(f"{preset:<16}{v['seeds']} locked seeds · {v['symbols']} symbols · {v['years']:g} y · created {v['created']}")
    for fam, n in st["openings"].items():
        typer.echo(f"  opened {n}× by {fam}")


@vault_app.command("evaluate")
def vault_evaluate(strategy: str = typer.Argument(...), param: list[str] = typer.Option([], "--param", "-p"),
                   preset: str = typer.Option("realistic"), profile: str = typer.Option("Normal", "--profile"),
                   confirm: bool = typer.Option(False, "--yes", help="Confirm opening the vault (it is recorded)."),
                   workers: Optional[int] = typer.Option(None, "--workers"), home: Optional[Path] = HomeOpt) -> None:
    """Final verdict on the locked seeds. Every opening is recorded and counted as an attempt."""
    from stm.robustness import multiverse, vault

    store = _store(home)
    n_prev = vault.openings(store, strategy)
    if not confirm:
        _fail(f"opening the vault is recorded (opened {n_prev}× so far for this strategy); re-run with --yes")
    si = _suite_input(home, strategy, param, None, preset, 10, 10, 42, 20, profile, workers, 15.0)
    typer.echo("development multiverse (for comparison) ...")
    dev = multiverse.multiverse(si)
    from stm.robustness.common import record_trials
    record_trials(store, strategy, dev.details.get("markets", 0), "robustness", "vault comparison multiverse")
    dev_med = (dev.details.get("percentiles") or {}).get("cagr_pct", {}).get("p50")
    typer.echo(f"  {dev.result}")
    typer.echo("opening the vault ...")
    r = vault.evaluate(si, preset=preset, dev_median_cagr=dev_med)
    typer.secho(f"{r.status}: {r.result}", fg=_STATUS_COL.get(r.status))


@app.command("adversarial")
def adversarial_cmd(strategy: str = typer.Argument(...), param: list[str] = typer.Option([], "--param", "-p"),
                    iterations: int = typer.Option(4), population: int = typer.Option(12),
                    symbols: int = typer.Option(5, help="Symbols per candidate market (speed)."),
                    years: float = typer.Option(10), metric: str = typer.Option("calmar"),
                    profile: str = typer.Option("Normal", "--profile"),
                    workers: Optional[int] = typer.Option(None, "--workers"), home: Optional[Path] = HomeOpt) -> None:
    """Search realistic markets that break the strategy; the worst are saved as presets + markets."""
    from stm.robustness import adversarial
    from stm.robustness.common import record_trials

    si = _suite_input(home, strategy, param, None, "realistic", symbols, years, 42, 1, profile, workers, 15.0)
    r = adversarial.search(si, iterations=iterations, population=population, metric=metric, symbols=symbols, years=years)
    record_trials(si.store, strategy, r.details.get("evaluated", 0) + r.details.get("rejected", 0), "adversarial")
    typer.secho(f"{r.status}: {r.result}", fg=_STATUS_COL.get(r.status))
    for w in r.details.get("worst", []):
        typer.echo(f"  {w['preset']:<28} CAGR {w.get('cagr_pct') or 0:+6.1f} %  max DD {w.get('max_dd_pct') or 0:6.1f} %  "
                   f"{w.get('market_id', w.get('error', ''))}")


@app.command("trials")
def trials_cmd(strategy: str = typer.Argument(...), home: Optional[Path] = HomeOpt) -> None:
    """Attempts counted for a strategy family (used by the Deflated Sharpe test)."""
    from stm.robustness.common import family_of, trials

    tr = trials(_store(home), strategy)
    typer.echo(f"{family_of(strategy)}: {tr['count']} attempts · " + ", ".join(f"{k} {v}" for k, v in tr["by_kind"].items()))


@app.command("robustness")
def robustness_list(home: Optional[Path] = HomeOpt) -> None:
    """Saved robustness runs."""
    from stm.robustness import suite

    for r in suite.list_saved(_store(home)):
        typer.echo(f"{r['id']}  {r['created']}  {r['strategy']:<28}{r['verdict']:<10} "
                   f"{r['pass']} pass · {r['watch']} watch · {r['fail']} fail")


@app.command("ui")
def ui_cmd(port: Optional[int] = typer.Option(None, "--port", help="Port (default: stm.toml [api] port, or the next free one)."),
           browser: bool = typer.Option(False, "--browser", help="Open in the default browser instead of the app window."),
           home: Optional[Path] = HomeOpt) -> None:
    """Start the app: local API + the 1280 x 720 window."""
    from stm.api.server import serve

    _load(home)
    serve(home, port, window=not browser, browser=browser, echo=typer.echo)


@app.command("api")
def api_cmd(port: Optional[int] = typer.Option(None, "--port"), home: Optional[Path] = HomeOpt) -> None:
    """Run only the local API server (127.0.0.1)."""
    from stm.api.server import serve

    _load(home)
    serve(home, port, window=False, browser=False, echo=typer.echo)


def _safe_streams() -> None:
    """Never crash on characters the console code page can't show (e.g. cp1252 + '≈')."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def main() -> None:
    _safe_streams()
    if len(sys.argv) == 1:
        # double-clicked stm.exe (or plain `stm`): open the app; `stm --help` lists the commands
        if getattr(sys, "frozen", False):
            from stm.config import GUI_EXE
            gui = Path(sys.executable).with_name(GUI_EXE)
            if gui.is_file():                  # the windowed app (tray icon, no console)
                import subprocess
                subprocess.Popen([str(gui)], close_fds=True,
                                 creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
                return
        sys.argv.append("ui")
        try:
            app(standalone_mode=False)
        except BaseException as exc:          # keep the console open so the error can be read
            if isinstance(exc, (KeyboardInterrupt, SystemExit)) and not getattr(exc, "code", 0):
                return
            import traceback
            traceback.print_exc()
            try:
                input("\nStrategyTestMockUp could not start. Press Enter to close ...")
            except EOFError:
                pass
            raise SystemExit(1)
        return
    app()


if __name__ == "__main__":
    main()
