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

import json
import math
import mimetypes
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
UI = HERE / "negibot_ui"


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
NAME = "ねぎ塩"


def new_game(body):
    keys = body["players"]
    if not 2 <= len(keys) <= 4:
        raise ValueError("players must be 2 to 4")
    game = Game(
        [PLAYERS[k][1](color) for k, color in zip(keys, Color)],
        discard_limit=int(body.get("discard_limit", 7)),
        friendly_robber=bool(body.get("friendly_robber", False)),
        vps_to_win=int(body.get("vps_to_win", 10)),
        catan_map=build_map(body.get("map_template", "BASE")),
    )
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
        del LOGS[game.id]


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


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data, status=200, kind="application/json"):
        if kind == "application/json":
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def safely(self, fn):
        try:
            fn()
        except (ConnectionError, BrokenPipeError):
            pass
        except KeyError as error:
            self.send({"error": f"not found: {error}"}, 404)
        except ValueError as error:
            self.send({"error": str(error)}, 400)
        except Exception as error:
            traceback.print_exc()
            self.send({"error": str(error)}, 500)

    def do_GET(self):
        self.safely(self.get)

    def do_POST(self):
        self.safely(self.post)

    def get(self):
        path = urlparse(self.path).path
        parts = path.strip("/").split("/")
        if path == "/api/players":
            return self.send(
                [
                    {"key": k, "name": name, "description": "", "is_bot": c.IS_BOT, "params": []}
                    for k, (name, c) in PLAYERS.items()
                ]
            )
        if parts[:2] == ["api", "games"]:
            game, lock = GAMES[parts[2]]
            with lock:
                if parts[-1] == "mcts-analysis":
                    return self.send(
                        {
                            "success": True,
                            "probabilities": win_probabilities(game),
                            "state_index": len(game.state.action_records),
                        }
                    )
                return self.send(view(game))
        file = (UI / path.lstrip("/")).resolve()
        if not file.is_relative_to(UI) or not file.is_file():
            file = UI / "index.html"
        kind = {".js": "text/javascript", ".css": "text/css"}.get(
            file.suffix, mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        )
        self.send(file.read_bytes(), kind=kind)

    def post(self):
        if self.headers.get("Origin", "").split("//")[-1] not in (
            "",
            self.headers.get("Host", ""),
        ):
            return self.send({"error": "forbidden"}, 403)
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.loads(raw) if raw else None
        parts = urlparse(self.path).path.strip("/").split("/")
        if parts == ["api", "games"]:
            return self.send(new_game(body))
        if parts[:2] == ["api", "games"] and parts[-1] == "actions":
            game, lock = GAMES[parts[2]]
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


def main():
    global NAME
    if "--name" in sys.argv[:-1]:
        NAME = sys.argv[sys.argv.index("--name") + 1]
    url = f"http://localhost:{PORT}"
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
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
