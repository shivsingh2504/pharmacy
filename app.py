"""Serve the static pharmacy forecast dashboard on Render's assigned port."""

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "website"


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _health(self, include_body):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        if include_body:
            self.wfile.write(b"ok\n")

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/healthz":
            self._health(include_body=True)
            return
        super().do_GET()

    def do_HEAD(self):
        if self.path.split("?", 1)[0] == "/healthz":
            self._health(include_body=False)
            return
        super().do_HEAD()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), DashboardHandler)
    print(f"Serving pharmacy dashboard on 0.0.0.0:{port}", flush=True)
    server.serve_forever()
