"""ブラウザで NegiBot2 と対戦するためのプログラム

使い方（venvを有効にしてから）:
    python research/play_negibot.py
自動で開くページ（http://localhost:5001）で遊ぶ。終わるときは Ctrl+C。

対局の記録は logs フォルダに「カタン対局記録」と同じ形式のJSONで自動保存される。
記録に残す自分の名前は、次のように変えられる:
    python research/play_negibot.py --name ねぎ塩

このPCの中だけで動く。止めると、途中の対局の続きはできない（記録は残る）。
画面は Catanatron (https://github.com/bcollazo/catanatron, GPL-3.0) のものを少し直して使っている。
"""

import ipaddress
import json
import math
import mimetypes
import socket
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "catan"))

from catanatron import ActionType, Color, Game, Player
from catanatron.models.map import build_map
from catanatron.players.minimax import AlphaBetaPlayer
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.serialization import action_from_json, web_view

from catan_log import LOG_DIR, GameLog, bot_names
from negibot2 import NegiBot2, public_features, self_features

PORT = 5001
UI = (HERE / "negibot_ui").resolve()
MAX_BODY_BYTES = 65536
MAX_GAMES = 32
MAX_CONNECTIONS = 32
SOCKET_TIMEOUT = 30


class Human(Player):
    """画面から操作する人"""

    IS_BOT = False


PLAYERS = {
    "HUMAN": ("Human", Human),
    "NEGIBOT2": ("NegiBot2", NegiBot2),
    "AB": ("AlphaBeta", AlphaBetaPlayer),
    "F": ("ValueFunction", ValueFunctionPlayer),
    "W": ("Weighted Random", WeightedRandomPlayer),
}
try:
    from mybot import NegiBot

    PLAYERS["NEGIBOT"] = ("NegiBot (v1)", NegiBot)
except ImportError:
    pass

GAMES = {}  # id -> (Game, Lock)
LOGS = {}  # id -> GameLog
GAMES_LOCK = threading.Lock()
NAME = "ねぎ塩"


def _strict_int_range(val, lo, hi, name):
    if type(val) is not int or not lo <= val <= hi:
        raise ValueError(f"{name} must be an integer between {lo} and {hi}")
    return val


def new_game(body):
    if not isinstance(body, dict):
        raise ValueError("invalid request body")
    keys = body.get("players")
    if not isinstance(keys, list) or not 2 <= len(keys) <= 4 or any(not isinstance(k, str) or k not in PLAYERS for k in keys):
        raise ValueError("players must be 2 to 4 valid player keys")
    discard_limit = _strict_int_range(body.get("discard_limit", 7), 1, 30, "discard_limit")
    vps_to_win = _strict_int_range(body.get("vps_to_win", 10), 3, 30, "vps_to_win")
    friendly_robber = body.get("friendly_robber", False)
    if type(friendly_robber) is not bool:
        raise ValueError("friendly_robber must be a boolean")
    map_template = body.get("map_template", "BASE")
    if map_template != "BASE":
        raise ValueError("unsupported map_template")
    game = Game(
        [PLAYERS[k][1](color) for k, color in zip(keys, Color)],
        discard_limit=discard_limit,
        friendly_robber=friendly_robber,
        vps_to_win=vps_to_win,
        catan_map=build_map(map_template),
    )
    with GAMES_LOCK:
        while len(GAMES) >= MAX_GAMES:
            oldest = next(iter(GAMES))
            GAMES.pop(oldest, None)
            LOGS.pop(oldest, None)
        if GameLog.supports(game):
            names = bot_names(game.state.players)
            for p in game.state.players:
                if not p.is_bot:
                    names[p.color] = NAME
            LOGS[game.id] = GameLog(game, names, "AIとの対戦")
        GAMES[game.id] = (game, threading.Lock())
    return {"game_id": game.id}


def write_log(game):
    """記録に足し、ターンの終わりと対局の終わりにファイルへ書く"""
    with GAMES_LOCK:
        log = LOGS.get(game.id)
    if log is None:
        return
    try:
        log.update(game)
        last = game.state.action_records[-1].action.action_type
        if log.finished or last == ActionType.END_TURN:
            log.save()
            if log.finished:
                print(f"記録を保存しました: {log.path}")
    except Exception:  # 記録に失敗しても対局は続ける
        traceback.print_exc()
        print("この対局の記録は、ここで止まりました")
        with GAMES_LOCK:
            LOGS.pop(game.id, None)


def human_color(game):
    return next((p.color for p in game.state.players if not p.is_bot), None)


def view(game):
    """対局中は、人の席から見えるものだけを送る（相手の手札は枚数だけ）"""
    human = human_color(game)
    if human is None or game.winning_color() is not None:
        return web_view(game)
    return web_view(game, human.value)


def win_probabilities(game):
    """NegiBot2の評価関数による勝率の見込み（%）。人の席から見える情報だけを使う"""
    bot = NegiBot2(human_color(game) or game.state.current_color())
    bot.before(game)
    v = bot.view(game)
    ev = bot.evaluate
    scores = [
        ev.self_net(self_features(v)) if q == v.me else ev.public_net(public_features(v, q))
        for q in range(v.n)
    ]
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    return {c.value: round(100 * e / sum(exps)) for c, e in zip(game.state.colors, exps)}


def _valid_local_host(raw):
    if not isinstance(raw, str):
        return False
    raw = raw.strip()
    if not raw or len(raw) > 255 or any(ch.isspace() or ord(ch) < 32 for ch in raw):
        return False
    if raw.startswith("["):
        end = raw.find("]")
        if end < 2:
            return False
        host, rest = raw[1:end], raw[end + 1 :]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit() or rest[1:].startswith("0") or not 1 <= int(rest[1:]) <= 65535:
                return False
        try:
            ip = ipaddress.ip_address(host)
            return ip.version == 6 and ip.is_loopback
        except ValueError:
            return False
    if raw.count(":") > 1:
        return False
    host, sep, port_s = raw.partition(":")
    if sep and (not port_s.isdigit() or port_s.startswith("0") or not 1 <= int(port_s) <= 65535):
        return False
    if host.lower() == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.version == 4 and ip.is_loopback
    except ValueError:
        return False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = SOCKET_TIMEOUT

    def log_message(self, *args):
        pass

    def send(self, data, status=200, kind="application/json", cache_control="no-store"):
        if kind == "application/json":
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        if cache_control:
            self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def known_host(self):
        hosts = self.headers.get_all("Host") or []
        return len(hosts) == 1 and _valid_local_host(hosts[0])

    def same_origin(self, allow_none_fetch_site=False):
        host_raw = (self.headers.get("Host") or "").strip().lower()
        sfs = self.headers.get("Sec-Fetch-Site")
        allowed_sfs = ("same-origin", "none") if allow_none_fetch_site else ("same-origin",)
        if sfs is not None and sfs not in allowed_sfs:
            return False
        origin = self.headers.get("Origin")
        if origin is not None:
            parsed = urlparse(origin)
            if (
                parsed.scheme.lower() != "http"
                or parsed.netloc.lower() != host_raw
                or parsed.path
                or parsed.params
                or parsed.query
                or parsed.fragment
            ):
                return False
        elif not allow_none_fetch_site:
            ref = self.headers.get("Referer")
            if ref is not None:
                parsed = urlparse(ref)
                if parsed.scheme.lower() != "http" or parsed.netloc.lower() != host_raw:
                    return False
        return True

    def safely(self, fn):
        try:
            if not self.known_host():
                self.close_connection = True
                return self.send({"error": "forbidden"}, 403)
            fn()
        except (ConnectionError, BrokenPipeError, TimeoutError):
            self.close_connection = True
        except KeyError:
            self.send({"error": "not found"}, 404)
        except (ValueError, TypeError, RecursionError) as error:
            text = str(error) if type(error) is ValueError else "invalid request"
            self.send({"error": text}, 400)
        except Exception:
            traceback.print_exc()
            self.send({"error": "internal server error"}, 500)

    def do_GET(self):
        self.safely(self.get)

    def do_POST(self):
        self.safely(self.post)

    def get(self):
        path = urlparse(self.path).path
        parts = [p for p in path.strip("/").split("/") if p]
        if path == "/api/players":
            if not self.same_origin(allow_none_fetch_site=False):
                return self.send({"error": "forbidden"}, 403)
            return self.send(
                [
                    {"key": k, "name": name, "description": "", "is_bot": c.IS_BOT, "params": []}
                    for k, (name, c) in PLAYERS.items()
                ]
            )
        if parts[:2] == ["api", "games"]:
            if not self.same_origin(allow_none_fetch_site=False):
                return self.send({"error": "forbidden"}, 403)
            if len(parts) not in (3, 4):
                return self.send({"error": "not found"}, 404)
            with GAMES_LOCK:
                entry = GAMES.get(parts[2])
            if entry is None:
                return self.send({"error": "not found"}, 404)
            game, lock = entry
            with lock:
                if len(parts) == 4 and parts[3] == "mcts-analysis":
                    return self.send(
                        {
                            "success": True,
                            "probabilities": win_probabilities(game),
                            "state_index": len(game.state.action_records),
                        }
                    )
                if len(parts) == 3:
                    return self.send(view(game))
            return self.send({"error": "not found"}, 404)
        file = (UI / path.lstrip("/")).resolve()
        if not file.is_relative_to(UI) or not file.is_file():
            file = UI / "index.html"
        kind = {".js": "text/javascript", ".css": "text/css"}.get(
            file.suffix, mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        )
        self.send(file.read_bytes(), kind=kind, cache_control="private, max-age=300")

    def post(self):
        if not self.same_origin(allow_none_fetch_site=False):
            self.close_connection = True
            return self.send({"error": "forbidden"}, 403)
        if self.headers.get("Transfer-Encoding") is not None:
            self.close_connection = True
            return self.send({"error": "invalid request"}, 400)
        cl_headers = self.headers.get_all("Content-Length") or []
        if len(cl_headers) > 1:
            self.close_connection = True
            return self.send({"error": "invalid request"}, 400)
        raw_len = cl_headers[0].strip() if cl_headers else "0"
        if not raw_len.isdigit() or len(raw_len) > 10:
            self.close_connection = True
            return self.send({"error": "invalid request"}, 400)
        size = int(raw_len)
        if size > MAX_BODY_BYTES:
            self.close_connection = True
            return self.send({"error": "payload too large"}, 413)
        if size > 0:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype and ctype != "application/json":
                self.close_connection = True
                return self.send({"error": "unsupported media type"}, 415)
        raw = self.rfile.read(size) if size else b""
        if len(raw) != size:
            self.close_connection = True
            return self.send({"error": "invalid request"}, 400)
        body = json.loads(raw) if raw else None
        parts = [p for p in urlparse(self.path).path.strip("/").split("/") if p]
        if parts == ["api", "games"]:
            return self.send(new_game(body))
        if len(parts) == 4 and parts[:2] == ["api", "games"] and parts[3] == "actions":
            with GAMES_LOCK:
                entry = GAMES.get(parts[2])
            if entry is None:
                return self.send({"error": "not found"}, 404)
            game, lock = entry
            with lock:
                if game.winning_color() is None:
                    self.advance(game, body)
                    write_log(game)
                return self.send(view(game))
        self.send({"error": "not found"}, 404)

    @staticmethod
    def advance(game, body):
        if game.state.current_player().is_bot:
            if not body:
                game.play_tick()
            return
        if not body:
            return
        action = action_from_json(body)
        if action not in game.playable_actions:
            raise ValueError(f"いまはできない行動です: {action}")
        game.play_tick(decide_fn=lambda player, g, actions: action)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, server_address, RequestHandlerClass, max_connections=MAX_CONNECTIONS):
        self._conn_sem = threading.BoundedSemaphore(max_connections)
        super().__init__(server_address, RequestHandlerClass)

    def server_bind(self):
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def process_request(self, request, client_address):
        if not self._conn_sem.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._conn_sem.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()


def main():
    global NAME
    if "--name" in sys.argv[:-1]:
        NAME = sys.argv[sys.argv.index("--name") + 1]
    url = f"http://localhost:{PORT}"
    server = Server(("127.0.0.1", PORT), Handler)
    print(f"{url} を開いてください（終わるときは Ctrl+C）")
    print(f"対局の記録の保存先: {LOG_DIR}")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("終了しました")


if __name__ == "__main__":
    main()
