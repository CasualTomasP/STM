"""cTrader credentials: environment variables seed them, a user-only token file keeps the rotated pair.

Refresh tokens rotate on use (the old pair stops working), so the pair that is current lives in
`%USERPROFILE%\\.stm\\ctrader_tokens.json` (outside the app folder: builds never touch it). Tokens are never logged.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ENV = {"client_id": "CTRADER_CLIENT_ID", "client_secret": "CTRADER_CLIENT_SECRET", "access_token": "CTRADER_ACCESS_TOKEN",
       "refresh_token": "CTRADER_REFRESH_TOKEN", "account_id": "CTRADER_ACCOUNT_ID"}
GRANT_URL = "https://id.ctrader.com/my/settings/openapi/grantingaccess/"
TOKEN_URL = "https://openapi.ctrader.com/apps/token"


class CredentialsMissing(RuntimeError):
    pass


def token_path() -> Path:
    return Path(os.environ.get("USERPROFILE") or Path.home()) / ".stm" / "ctrader_tokens.json"


def _restrict(path: Path) -> None:
    """Current user only: icacls on Windows, mode 600 elsewhere. A failure leaves the (user-profile) default."""
    try:
        if sys.platform == "win32":
            user = os.environ.get("USERNAME", "")
            if user:
                subprocess.run(["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:F"], check=True,
                               capture_output=True, timeout=20)
        else:
            os.chmod(path, 0o600)
    except (OSError, subprocess.SubprocessError):
        pass


def save(access_token: str, refresh_token: str, path: Path | None = None) -> Path:
    """Write the rotated pair atomically (temp file in the same folder, then replace)."""
    path = Path(path or token_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"access_token": access_token, "refresh_token": refresh_token}), encoding="utf-8")
    _restrict(tmp)
    os.replace(tmp, path)
    return path


def load(env: dict | None = None, path: Path | None = None) -> dict:
    """client_id, client_secret, account_id from the environment; access / refresh token from the file first, else env."""
    env = os.environ if env is None else env
    out = {k: env.get(v) or None for k, v in ENV.items()}
    p = Path(path or token_path())
    if p.is_file():
        try:
            saved = json.loads(p.read_text(encoding="utf-8"))
            for k in ("access_token", "refresh_token"):
                if saved.get(k):
                    out[k] = saved[k]
        except (OSError, ValueError):
            pass
    if out["account_id"]:
        out["account_id"] = int(out["account_id"])
    return out


def require(creds: dict, *keys: str) -> None:
    missing = [ENV[k] for k in keys if not creds.get(k)]
    if missing:
        raise CredentialsMissing("Set the environment variable(s) " + ", ".join(missing)
                                 + " (see `stm ctrader login` for the tokens).")


def grant_url(client_id: str, redirect_uri: str) -> str:
    q = urllib.parse.urlencode({"client_id": client_id, "redirect_uri": redirect_uri, "scope": "accounts",
                                "product": "web"})
    return f"{GRANT_URL}?{q}"


def exchange_code(creds: dict, code: str, redirect_uri: str, path: Path | None = None) -> None:
    """Trade the pasted authorisation code for the token pair and store it (the pair itself is not returned)."""
    q = urllib.parse.urlencode({"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri,
                                "client_id": creds["client_id"], "client_secret": creds["client_secret"]})
    with urllib.request.urlopen(f"{TOKEN_URL}?{q}", timeout=30) as r:
        data = json.loads(r.read())
    if "accessToken" not in data or "refreshToken" not in data:
        raise RuntimeError(f"cTrader did not return tokens ({data.get('errorCode') or data.get('description') or 'unknown error'})")
    save(data["accessToken"], data["refreshToken"], path)
