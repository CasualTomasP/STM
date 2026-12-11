"""Minimal Chrome DevTools Protocol client over a raw websocket (no dependency): drives headless Edge / Chrome for UI checks."""

import base64
import json
import os
import socket
import struct
import subprocess
import time
import urllib.request

EDGE = next((p for p in ("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
                         "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
                         "C:/Program Files/Google/Chrome/Application/chrome.exe") if os.path.isfile(p)), None)


class WS:
    def __init__(self, url):
        host, rest = url[5:].split("/", 1)
        h, p = host.split(":")
        self.s = socket.create_connection((h, int(p)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET /{rest} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.s.recv(4096)
        self.buf = buf.split(b"\r\n\r\n", 1)[1]
        self.i = 0

    def _read(self, n):
        while len(self.buf) < n:
            d = self.s.recv(1 << 20)
            if not d:
                raise EOFError
            self.buf += d
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def send(self, obj):
        data = json.dumps(obj).encode()
        hdr = bytearray([0x81])
        n = len(data)
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            hdr += bytes([0x80 | 127]) + struct.pack(">Q", n)
        mask = os.urandom(4)
        self.s.sendall(bytes(hdr) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def recv(self):
        msg = b""
        while True:
            b1, b2 = self._read(2)
            n = b2 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            msg += self._read(n)
            if b1 & 0x80:
                return json.loads(msg) if (b1 & 0xF) in (1, 2) else {}

    def call(self, method, **params):
        self.i += 1
        self.send({"id": self.i, "method": method, "params": params})
        while True:
            r = self.recv()
            if r.get("id") == self.i:
                if "error" in r:
                    raise RuntimeError(r["error"])
                return r["result"]


def launch(profile, port=9333):
    proc = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
                             "--no-first-run", "--disable-gpu", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
            tab = next(t for t in tabs if t["type"] == "page")
            return proc, WS(tab["webSocketDebuggerUrl"])
        except Exception:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("browser did not start")


def shot(ws, path):
    open(path, "wb").write(base64.b64decode(ws.call("Page.captureScreenshot", format="png")["data"]))


def ev(ws, expr):
    r = ws.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
    if "exceptionDetails" in r:
        raise RuntimeError(r["exceptionDetails"])
    return r["result"].get("value")
