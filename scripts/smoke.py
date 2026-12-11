"""Smoke test of a build folder (run by build.ps1, or by hand):

    python scripts/smoke.py dist/stm

Uses only the built stm.exe for the app itself; this interpreter only drives it (HTTP + MCP client).
Works in a throw-away workspace, so the build folder's own db/ stays clean.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REL = Path(sys.argv[1]).resolve()
EXE = REL / "stm.exe"
checks: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, info: str = "") -> None:
    checks.append((name, ok, info))
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({info})" if info and not ok else ""))


def stm(*args, home=None, timeout=600) -> subprocess.CompletedProcess:
    cmd = [str(EXE), *args] + (["--home", str(home)] if home else [])
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(url: str):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def _ps(cmd: str) -> str:
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60)
    return r.stdout.strip()


def _wait_app(home: Path, timeout: float = 30.0) -> int | None:
    """Wait until the app in `home` serves and shows its window; returns the app's pid."""
    af = home / "db" / "app.json"
    end = time.time() + timeout
    while time.time() < end:
        time.sleep(0.25)
        if not af.is_file():
            continue
        try:
            info = json.loads(af.read_text(encoding="utf-8"))
            if get(info["url"] + "/api/status").get("app") != "StrategyTestMockUp":
                continue
        except Exception:
            continue
        if _ps(f"(Get-Process -Id {info['pid']}).MainWindowTitle") == "StrategyTestMockUp":
            return int(info["pid"])
    return None


def _alive(pid: int) -> bool:
    return _ps(f"[bool](Get-Process -Id {pid} -ErrorAction SilentlyContinue)") == "True"


def gui_lifecycle(home: Path) -> None:
    import os

    gui_exe = REL / "StrategyTestMockUp.exe"
    check("build has StrategyTestMockUp.exe", gui_exe.is_file())
    if not gui_exe.is_file():
        return
    env = {**os.environ, "STM_HOME": str(home)}
    af = home / "db" / "app.json"
    af.unlink(missing_ok=True)
    p = subprocess.Popen([str(gui_exe)], env=env)
    pid = None
    try:
        pid = _wait_app(home)
        check("StrategyTestMockUp.exe: server + app window", pid == p.pid, f"pid {pid}")
        log = (home / "db" / "app.log")
        check("windowed app logs to db/app.log", log.is_file() and "running at" in log.read_text(encoding="utf-8"))
        check("tray icon started", log.is_file() and "tray icon not available" not in log.read_text(encoding="utf-8"))
        second = subprocess.Popen([str(gui_exe)], env=env)
        try:
            code = second.wait(20)
        except subprocess.TimeoutExpired:
            second.kill()
            code = None
        focused = code == 0 and _alive(p.pid)
        check("second launch focuses the running app and exits", focused, f"exit {code}")
        _ps(f"(Get-Process -Id {p.pid}).CloseMainWindow() | Out-Null")
        try:
            p.wait(20)
            closed = True
        except subprocess.TimeoutExpired:
            closed = False
        check("closing the window quits the app", closed and not af.exists())
        if not (focused and closed and not af.exists()) and log.is_file():
            print("  --- db/app.log (tail) ---")
            print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]))
    finally:
        if p.poll() is None:
            p.kill()

    # double-click on stm.exe hands over to the windowed app
    af.unlink(missing_ok=True)
    c = subprocess.Popen([str(EXE)], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    try:
        code = c.wait(20)
    except subprocess.TimeoutExpired:
        c.kill()
        code = None
    pid = _wait_app(home)
    check("stm.exe without arguments starts the windowed app", code == 0 and pid is not None and pid != c.pid,
          f"exit {code}, app pid {pid}")
    if pid:
        _ps(f"(Get-Process -Id {pid}).CloseMainWindow() | Out-Null")
        end = time.time() + 20
        while _alive(pid) and time.time() < end:
            time.sleep(0.5)
        if _alive(pid):
            _ps(f"Stop-Process -Id {pid} -Force")
    # MCP config always points to the console exe
    r = stm("mcp", "config", home=home)
    check("MCP config uses stm.exe", "stm.exe" in r.stdout and "StrategyTestMockUp.exe" not in r.stdout, r.stdout[-200:])


def main() -> int:
    r = stm("version")
    check("stm.exe version", r.returncode == 0 and r.stdout.strip() != "", r.stderr[-300:])
    r = stm("paths")
    check("paths resolve inside the build folder", r.returncode == 0 and str(REL / "db") in r.stdout
          and "missing" not in r.stdout, r.stdout[-300:])
    check("build ships example strategies", (REL / "db" / "strategies" / "ema_cross_rsi").is_dir())
    for d in ("exports/market", "exports/strategy", "exports/runs", "docs"):
        check(f"build has {d}/", (REL / d).is_dir())

    home = Path(tempfile.mkdtemp(prefix="stm-smoke-"))
    try:
        check("init", stm("init", home=home).returncode == 0)
        r = stm("market", "new", "--symbols", "2", "--years", "2", "--seed", "1", home=home)
        check("market new", r.returncode == 0, r.stderr[-300:])
        mid = next((home / "db" / "markets").iterdir()).name
        stm("market", "export", mid, "--csv", home=home)
        check("market CSV export", len(list((home / "exports" / "market").glob("*.csv"))) == 3)
        r = stm("run", "ema_cross_rsi", "-m", mid, home=home)
        check("backtest run + report", r.returncode == 0 and any((home / "db" / "runs").glob("r-*/report.html")),
              r.stderr[-300:])
        r = stm("strategy", "export", "donchian_breakout", "--format", "bundle", home=home)     # library strategy -> bundle
        check("library strategy export (bundle)", r.returncode == 0
              and len(list((home / "exports" / "strategy").glob("*.stm.json"))) == 1, r.stderr[-300:])
        r = stm("strategy", "export", "ema_cross_rsi", "--format", "zip", home=home)
        z = list((home / "exports" / "strategy").glob("*.zip"))
        check("strategy export (zip)", r.returncode == 0 and len(z) == 1, r.stderr[-300:])
        if z:
            r = stm("strategy", "verify", str(z[0]), home=home)
            check("export reproduces reference backtest", r.returncode == 0, (r.stdout + r.stderr)[-300:])
        r = stm("robust", "ma_cross", "--markets", "3", "--tests", "multiverse,null,costs", home=home)
        check("robustness suite (process pool)", r.returncode == 0 and any((home / "db" / "robustness").glob("rb-*/report.html")),
              (r.stdout + r.stderr)[-400:])

        # local API + UI pages
        port = free_port()
        api = subprocess.Popen([str(EXE), "api", "--port", str(port), "--home", str(home)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            url = f"http://127.0.0.1:{port}"
            st = None
            for _ in range(120):
                try:
                    st = get(url + "/api/status")
                    break
                except Exception:
                    time.sleep(0.25)
            check("API starts", st is not None and st.get("app") == "StrategyTestMockUp")
            for page in ("/market", "/strategy", "/backtest", "/robustness", "/runs", "/static/css/app.css"):
                try:
                    with urllib.request.urlopen(url + page, timeout=30) as resp:
                        ok = resp.status == 200
                except Exception as exc:  # noqa: BLE001
                    ok = False
                check(f"page {page}", ok)

            # MCP: a real client starts `stm.exe mcp serve`
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            async def mcp_check():
                p = StdioServerParameters(command=str(EXE), args=["mcp", "serve", "--home", str(home)])
                async with stdio_client(p) as (r_, w_):
                    async with ClientSession(r_, w_) as s:
                        await s.initialize()
                        names = [t.name for t in (await s.list_tools()).tools]
                        res = await s.call_tool("list_markets", {})
                        return names, res.is_error

            names, err = asyncio.run(asyncio.wait_for(mcp_check(), 120))
            check("MCP serve: 9 tools", len(names) == 9, str(names))
            check("MCP tool call", not err)
        finally:
            api.terminate()
            try:
                api.wait(10)
            except subprocess.TimeoutExpired:
                api.kill()
        # windowed app: StrategyTestMockUp.exe (window + tray, no console)
        gui_lifecycle(home)
    finally:
        shutil.rmtree(home, ignore_errors=True)

    failed = [c for c in checks if not c[1]]
    print(f"{len(checks) - len(failed)} of {len(checks)} smoke checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
