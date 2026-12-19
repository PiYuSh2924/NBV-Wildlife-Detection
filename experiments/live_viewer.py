"""Run the simulation live and watch it in the browser.

  python experiments/live_viewer.py            # opens http://localhost:8010

Same viewer as the website, but any forest number and scenario can be simulated on the spot. The
page is served to this computer only.
"""
from __future__ import annotations

import argparse, base64, functools, json, sys, threading, webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from export_viewer import base_config  # noqa: E402
from nbv_wildlife.episode import run_episode  # noqa: E402
from nbv_wildlife.recording import Recorder, webp, world_payload  # noqa: E402
from nbv_wildlife.scenarios import SCENARIOS, apply_scenario  # noqa: E402
from nbv_wildlife.world import GroundTruthWorld  # noqa: E402

METHODS = base_config().methods
MAX_SEED = 999_999


class Stopped(Exception):
    """The browser went away."""


def parse_request(query):
    q = {k: v[0] for k, v in parse_qs(query).items()}
    scenario, seed, method = q.get("scenario", "baseline"), int(q.get("seed", "1")), q.get("method", METHODS[0])
    if scenario not in SCENARIOS or method not in METHODS or not 0 <= seed <= MAX_SEED:
        raise ValueError("unknown scenario, planner or forest number")
    return scenario, seed, method


def build(scenario, seed):
    cfg = apply_scenario(base_config(), scenario)
    return cfg, GroundTruthWorld(cfg.world, seed, seed, cfg.realism)


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return super().do_GET()
        try:
            if url.path == "/api/ping":
                return self._json(dict(live=True))
            scenario, seed, method = parse_request(url.query)
        except ValueError as e:
            return self._json(dict(error=str(e)), 400)
        if url.path == "/api/world":
            cfg, world = build(scenario, seed)
            return self._json(world_payload(world, cfg))
        if url.path == "/api/run":
            return self._run(scenario, seed, method)
        return self._json(dict(error="not found"), 404)

    def _json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _run(self, scenario, seed, method):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def send(payload, frame, belief):
            payload["photo"] = "data:image/webp;base64," + base64.b64encode(webp(frame, 70)).decode()
            payload["belief"] = base64.b64encode(belief.tobytes()).decode()
            self._event("step", payload)

        try:
            cfg, world = build(scenario, seed)
            run_episode(world, cfg, method, seed, on_step=Recorder(world, send).step)
            self._event("end", {})
        except Stopped:
            pass

    def _event(self, name, data):
        try:
            self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()
        except OSError as e:
            raise Stopped from e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, directory=str(ROOT / "web")))
    url = f"http://localhost:{a.port}/"
    print(f"Live simulation at {url} (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
