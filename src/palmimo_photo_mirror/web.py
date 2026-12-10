"""撮った写真（鏡像 + 両手両足の骨格線）をブラウザに出す小さな Web サーバー。"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources


class ViewerState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status = "準備中"
        self.heard = ""
        self.limbs: dict[str, str] = {}
        self.speech = ""
        self.photo_jpeg: bytes | None = None
        self.photo_version = 0
        self.photo_time = ""

    def update(self, **kw: object) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(self, k, v)

    def set_photo(self, jpeg: bytes) -> None:
        with self._lock:
            self.photo_jpeg = jpeg
            self.photo_version += 1
            self.photo_time = time.strftime("%H:%M:%S")

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "status": self.status,
                "heard": self.heard,
                "limbs": self.limbs,
                "speech": self.speech,
                "photo_version": self.photo_version,
                "photo_time": self.photo_time,
            }

    def photo(self) -> bytes | None:
        with self._lock:
            return self.photo_jpeg


def serve(state: ViewerState, port: int) -> ThreadingHTTPServer:
    index_html = resources.files(__package__).joinpath("static/index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(200, index_html, "text/html; charset=utf-8")
            elif path == "/api/state":
                body = json.dumps(state.snapshot(), ensure_ascii=False).encode()
                self._send(200, body, "application/json; charset=utf-8")
            elif path == "/photo.jpg":
                jpeg = state.photo()
                if jpeg is None:
                    self._send(404, b"no photo yet", "text/plain")
                else:
                    self._send(200, jpeg, "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *args: object) -> None:
            pass  # アクセスログで Portal のログを埋めない

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True, name="viewer-http").start()
    return server
