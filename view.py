#!/usr/bin/env python3
"""See and edit results copied from the Pi on any computer: the map, its photos and videos.

    python view.py                       # uses ./data, the folder run.py writes on the Pi
    python view.py --data pi_data        # another copy

Open http://localhost:8099/map. No camera, sensors or detector: the Pi does that work (run.py).
Copy the Pi's data folder first, for example:

    scp -r capstone@<pi-address>:~/Desktop/capstone_web/data .
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from app.incidents import Incidents

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
MIME = {".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "application/javascript",
        ".jpg": "image/jpeg", ".avi": "video/x-msvideo"}
INCIDENTS: Incidents
CAPTURES: Path


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status: int = 200) -> None:
        self._send(json.dumps(data).encode(), "application/json", status)

    def _file(self, path: Path) -> None:
        if not path.is_file():
            return self._json({"error": "not found"}, 404)
        self._send(path.read_bytes(), MIME.get(path.suffix, "application/octet-stream"))

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/map"):
            self._file(WEB / "map.html")
        elif path.startswith("/web/"):
            self._file(WEB / Path(path).name)
        elif path.startswith("/captures/"):
            self._file(CAPTURES / Path(path).name)
        elif path == "/api/incidents":
            self._json(INCIDENTS.all())
        else:
            self._json({"error": "not on the laptop viewer: the live pages run on the Pi"}, 404)

    def do_PATCH(self) -> None:
        path = urlsplit(self.path).path
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            inc = INCIDENTS.edit(path.rsplit("/", 1)[-1], body) if path.startswith("/api/incidents/") else None
        except (TypeError, ValueError) as exc:
            return self._json({"error": str(exc)}, 422)
        self._json(inc) if inc else self._json({"error": "not found"}, 404)

    def do_DELETE(self) -> None:
        path = urlsplit(self.path).path
        ok = path.startswith("/api/incidents/") and INCIDENTS.delete(path.rsplit("/", 1)[-1])
        self._json({"ok": True}) if ok else self._json({"error": "not found"}, 404)


def main() -> None:
    global INCIDENTS, CAPTURES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8099)   # 8080 is often taken on Windows
    ap.add_argument("--data", default=str(ROOT / "data"), help="the data folder copied from the Pi")
    args = ap.parse_args()
    data = Path(args.data)
    if not (data / "incidents.json").is_file():
        raise SystemExit(f"no {data / 'incidents.json'}: copy the data folder from the Pi first (see view.py --help)")
    INCIDENTS, CAPTURES = Incidents(data / "incidents.json"), data / "captures"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://localhost:{args.port}/map   ({len(INCIDENTS.items)} incidents; Ctrl+C stops)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
