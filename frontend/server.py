"""Local web interface for the Rust Sueca engine."""

import sys

import argparse
import json
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "frontend" / "static"
BRIDGE = ROOT / "target" / "release" / "sueca-web-bridge"


def available_agents():
    agents = [{"id": "heuristic", "label": "Heuristic"}, {"id": "random", "label": "Random"}]
    registry = tomllib.loads((ROOT / "agents/registry.toml").read_text(encoding="utf-8"))
    for agent_id, info in registry["agents"].items():
        command = info.get("command", "")
        if info.get("status") != "ready" or not command:
            continue
        if "/" in command or "\\" in command:
            ready = (ROOT / command).is_file()
        else:
            directory = ROOT / info.get("workdir", ".")
            required = info["args"][0] if command == "mono" else "upstream"
            ready = shutil.which(command) and (directory / required).exists()
        if ready:
            label = {"destrunfai": "DestrunfAI", "destrunfai:human": "DestrunfAI Human"}.get(agent_id, agent_id)
            if agent_id == "destrunfai:human" and not (ROOT / "agents/destrunfai/weights/destrunfai_human.szw").is_file():
                continue
            agents.append({"id": agent_id, "label": label})
    return agents


class Session:
    def __init__(self):
        self.process = None
        self.state = None
        self.id = None
        self.lock = threading.Lock()
        self.record_path = None
        self.agents = None
        self.budget = None
        self.recorded_hand = 0

    def stop(self):
        process, self.process = self.process, None
        self.state = None
        self.id = None
        if process is not None:
            try:
                if process.poll() is None:
                    process.stdin.write("QUIT\n")
                    process.stdin.flush()
                    process.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
                process.wait()
            finally:
                process.stdin.close()
                process.stdout.close()

    def read(self):
        line = self.process.stdout.readline().strip()
        if line.startswith("ERR ") or not line:
            message = line[4:] if line else "The engine stopped unexpectedly."
            self.stop()
            raise RuntimeError(message)
        self.state = json.loads(line)
        self.state["gameId"] = self.id
        if (self.record_path is not None and self.state["phase"] == "trick"
                and self.state["trick"] == 10 and self.recorded_hand != self.state["handNumber"]):
            hand = self.state
            with self.record_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps({
                    "game_id": self.id, "hand": hand["handNumber"], "agents": ["human", *self.agents],
                    "time_ms": self.budget, "trump": hand["trump"], "trump_owner": hand["trumpOwner"],
                    "tricks": hand["history"], "card_points": hand["points"], "match_points": hand["matchPoints"],
                }) + "\n")
            self.recorded_hand = hand["handNumber"]
        return self.state

    def start(self, body):
        ids = body.get("agents")
        budget = body.get("timeMs", 90)
        allowed = {agent["id"] for agent in available_agents()}
        if not isinstance(ids, list) or len(ids) != 3 or any(not isinstance(i, str) or i not in allowed for i in ids):
            raise ValueError("Please select three available agents.")
        if type(budget) is not int or budget not in (30, 90, 200):
            raise ValueError("Invalid search budget.")
        self.stop()
        self.id = secrets.token_hex(16)
        self.agents = ids
        self.budget = budget
        self.recorded_hand = 0
        self.process = subprocess.Popen(
            [str(BRIDGE), *ids, str(secrets.randbits(64)), str(budget)], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
        )
        return self.read()

    def command(self, body, move):
        if self.process is None or body.get("gameId") != self.id:
            raise ValueError("Start a new game first.")
        phase = self.state["phase"]
        if move:
            card = body.get("card")
            if type(card) is not int or card not in self.state["legal"]:
                raise ValueError("That card cannot be played.")
            command = f"PLAY {card}"
        else:
            if phase == "match" or (phase == "play" and self.state["turn"] == 0):
                raise ValueError("The game is waiting for your move.")
            command = "NEXT"
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        return self.read()


SESSION = Session()
FILES = {
    "/": (STATIC / "index.html", "text/html; charset=utf-8"),
    "/advisor": (STATIC / "index.html", "text/html; charset=utf-8"),
    "/advisor-worker.js": (STATIC / "advisor-worker.js", "text/javascript; charset=utf-8"),
    "/destrunfai-human.wasm": (ROOT / "target/web/destrunfai-human.wasm", "application/wasm"),
    "/advisor.js": (STATIC / "advisor.js", "text/javascript; charset=utf-8"),
    "/style.css": (STATIC / "style.css", "text/css; charset=utf-8"),
    "/game.js": (STATIC / "game.js", "text/javascript; charset=utf-8"),
    "/possibilities.js": (STATIC / "possibilities.js", "text/javascript; charset=utf-8"),
    "/logo.png": (ROOT / "agents/destrunfai/logo.png", "image/png"),
}


class Handler(BaseHTTPRequestHandler):
    def send(self, code, payload, content_type="application/json; charset=utf-8"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/agents":
            self.send(200, available_agents())
        elif self.path.partition("?")[0] in FILES:
            path, content_type = FILES[self.path.partition("?")[0]]
            if path.is_file():
                self.send(200, path.read_bytes(), content_type)
            else:
                self.send(404, {"error": "Asset has not been built"})
        else:
            self.send(404, {"error": "Not found"})

    def do_POST(self):
        if self.path not in ("/api/start", "/api/move", "/api/next"):
            self.send(404, {"error": "Not found"})
            return
        origin = self.headers.get("Origin")
        allowed_origins = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
        if (origin and origin not in allowed_origins) or self.headers.get_content_type() != "application/json":
            self.send(403, {"error": "Invalid request origin or content type"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Expected an object")
            with SESSION.lock:
                if self.path == "/api/start":
                    result = SESSION.start(body)
                else:
                    result = SESSION.command(body, self.path == "/api/move")
            self.send(200, result)
        except (ValueError, json.JSONDecodeError) as error:
            self.send(400, {"error": str(error)})
        except (RuntimeError, OSError) as error:
            self.send(500, {"error": str(error)})


class LocalServer(ThreadingHTTPServer):
    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--record-games", type=Path, help="Append completed hands to a local JSONL file (opt-in)")
    parser.add_argument("--no-build", action="store_true", help="Use existing release binaries")
    args = parser.parse_args()
    if args.record_games is not None:
        SESSION.record_path = args.record_games.resolve()
        SESSION.record_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_build:
        subprocess.run([sys.executable, ROOT / "scripts/export_web.py"], check=True)
        subprocess.run(["cargo", "build", "--release", "-p", "destrunfai"], cwd=ROOT, check=True)
        subprocess.run(["cargo", "build", "--release", "--manifest-path", "frontend/bridge/Cargo.toml", "--target-dir", "target"], cwd=ROOT, check=True)
    if not BRIDGE.is_file():
        raise SystemExit("Build the web bridge first (run without --no-build).")
    with LocalServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Sueca Arena: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with SESSION.lock:
                SESSION.stop()


if __name__ == "__main__":
    main()
