"""Loopback-only demo for inspecting routes through the same engine as the CLI."""

from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

ASSETS = Path(__file__).with_name("web")
SCENARIOS = {
    "migration": ("Plan a PostgreSQL backfill and review SQL indexes", ["postgres", "git"]),
    "review": ("Review a Python pull request and add regression tests", ["git"]),
    "research": ("Compare documents and verify the provenance of citations", []),
}


class DemoHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, router, **kwargs):
        self.router = router
        super().__init__(*args, **kwargs)

    def send_body(self, status, payload, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, status, value):
        self.send_body(status, json.dumps(value).encode(), "application/json")

    def allowed_host(self):
        port = self.server.server_port
        if self.headers.get("Host") in (f"localhost:{port}", f"127.0.0.1:{port}"):
            return True
        self.send_error(403)
        return False

    def do_GET(self):
        if not self.allowed_host():
            return
        entry = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/styles.css": ("styles.css", "text/css; charset=utf-8"),
            "/demo.js": ("demo.js", "text/javascript; charset=utf-8"),
        }.get(urlsplit(self.path).path)
        if entry:
            filename, content_type = entry
            self.send_body(200, (ASSETS / filename).read_bytes(), content_type)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.allowed_host():
            return
        if self.path != "/api/route":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 8192:
                raise ValueError("invalid request size")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("route request must be an object")
            scenario = data.get("scenario")
            method, selector = data.get("method"), data.get("selector")
            budget = data.get("budget")
            if (not isinstance(scenario, str) or scenario not in SCENARIOS
                    or method not in ("keyword", "bm25", "hybrid")
                    or selector not in ("optimal", "greedy")
                    or type(budget) is not int or not 0 <= budget <= 5000):
                raise ValueError("invalid scenario, budget, ranker or selector")
            query, capabilities = SCENARIOS[scenario]
            route = self.router.route(query, budget, capabilities=capabilities,
                                      method=method, strategy=selector)
            self.send_json(200, {"query": query, "capabilities": capabilities, **route})
        except ValueError as error:
            self.send_json(400, {"error": str(error)})


def serve(router, port):
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    with ThreadingHTTPServer(("127.0.0.1", port), partial(DemoHandler, router=router)) as server:
        print(f"SkillRouter simulator: http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
