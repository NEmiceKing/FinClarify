"""Serve only the local LLM Clarify demo. Custom questions stay in memory."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock

from protocol import ROOT


def validate(text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1000:
        raise ValueError("Please enter 1 to 1,000 characters.")
    if "<|" in text or "|>" in text or "\x00" in text:
        raise ValueError("Do not include model control tokens.")
    return text.strip()


class LocalDemo(ThreadingHTTPServer):
    def __init__(self, port, local_dir, device):
        self.local_dir, self.device = local_dir, device
        self.lock = Lock()
        self.engine = None
        self.page = (ROOT / "demo/index.html").read_bytes()
        super().__init__(("127.0.0.1", port), Handler)
        self.hosts = {f"{name}:{self.server_port}" for name in ("127.0.0.1", "localhost")}

    def compare(self, prompt):
        from build_demo import example
        from free_signals import signals
        from generate_free import Engine
        if self.engine is None:
            self.engine = Engine(self.local_dir, self.device)
        rows, states = self.engine.generate([prompt])
        return example(prompt, rows[0], signals(states[0]))


class Handler(BaseHTTPRequestHandler):
    def send(self, status, obj):
        body = obj if isinstance(obj, bytes) else json.dumps(obj, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if isinstance(obj, bytes)
                                          else "application/json") + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; img-src data:; connect-src 'self'; frame-ancestors 'none'")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # No question or response logs.

    def do_GET(self):
        if self.headers.get("Host") not in self.server.hosts:
            return self.send(403, {"error": "Local access only"})
        if self.path in ("/", "/index.html"):
            return self.send(200, self.server.page)
        if self.path == "/api/status":
            return self.send(200, dict(live=self.server.local_dir is not None,
                                       device=self.server.device, loaded=self.server.engine is not None))
        self.send(404, {"error": "Unknown path"})

    def do_POST(self):
        host = self.headers.get("Host")
        if (self.path != "/api/compare" or host not in self.server.hosts
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get("X-LLM-Clarify") != "local"
                or self.headers.get_content_type() != "application/json"
                or self.server.local_dir is None):
            return self.send(403, {"error": "Use the local demo in live mode."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 8192:
                raise ValueError("Invalid request length")
            data = json.loads(self.rfile.read(size))
            prompt = validate(data.get("prompt") if isinstance(data, dict) else None)
        except (ValueError, TypeError):
            return self.send(400, {"error": "Please check the question and its length."})
        if not self.server.lock.acquire(blocking=False):
            return self.send(409, {"error": "The local model is busy. Try again shortly."})
        try:
            result = self.server.compare(prompt)
        except ValueError as exc:
            return self.send(400, {"error": str(exc)})
        except Exception as exc:
            print(f"Local generation failed ({type(exc).__name__})", flush=True)
            return self.send(500, {"error": "Check the local model, device and dependencies."})
        finally:
            self.server.lock.release()
        self.send(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Load local weights on the first custom question")
    parser.add_argument("--local-dir", type=Path, default=ROOT / ".models" / "qwen")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.live and not (args.local_dir / "model.safetensors").is_file():
        parser.error("Live mode needs --local-dir pointing at the pinned Qwen snapshot")
    with LocalDemo(args.port, args.local_dir if args.live else None, args.device) as server:
        print(f"LLM Clarify · http://127.0.0.1:{server.server_port} · Ctrl+C to stop", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
