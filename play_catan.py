"""交渉できるカタン対戦（人1〜4人＋NegiBot2）

使い方（準備のしかたは README.md）:
    py play_catan.py
開いたページ（http://localhost:5002）で遊ぶ。終わるときは Ctrl+C。

ほかの人も同じWi-Fiのスマホやパソコンから参加できるようにする:
    ... play_catan.py --lan

対局の記録は logs フォルダに「カタン対局記録」と同じ形式のJSONで自動保存される。
止めると、途中の対局の続きはできない（記録は残る）。

タイルの画像のテーマ: Resources フォルダの中に、テーマごとのフォルダを作って画像を入れる。
    Resources/（テーマの名前）/forests.png hills.png pastures.png fields.png mountains.png desert.png
"""

from collections import deque
import ipaddress
import json
import os
import secrets
import socket
import sys
import threading
import time
import traceback
import unicodedata
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "catan"))

from board_ai import PLAYERS as LEARNED_PLAYERS, board_ai, learned_boards
from board_code import encode, read_board
from catan_engine import BANK_INITIAL, DEV_COUNTS, RESOURCES, ActionPrompt, ActionType

from catan_log import COLORS, LOG_DIR
from catan_table import FRAME, Table, custom_map

PORT = 5002
PAGE = HERE / "catan_table.html"
THEMES = HERE / "Resources"
# タイルの画像の名前（地形）と、そこで取れる資源
TERRAINS = {"forests": "wood", "hills": "brick", "pastures": "sheep", "fields": "wheat", "mountains": "ore", "desert": "desert"}
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
R = {r: i for i, r in enumerate(RESOURCES)}
DEVS = ("KNIGHT", "YEAR_OF_PLENTY", "MONOPOLY", "ROAD_BUILDING", "VICTORY_POINT")
PACE = {"fast": 0.35, "normal": 1.0, "slow": 2.0}
HOLD_SECONDS = 90
MAX_HOLDS_PER_TURN = 2
MAX_BODY_BYTES = 65536
MAX_THEME_IMAGE_BYTES = 10 * 1024 * 1024
MAX_CONNECTIONS = 64
MAX_POLLERS = 32
MAX_POLLERS_PER_IP = 6
SOCKET_TIMEOUT = 30
AI_NAMES = ("ボットA", "ボットB", "ボットC", "ボットD")
LEARNED_NAMES = ("学習ボットA", "学習ボットB", "学習ボットC", "学習ボットD")
_FORBIDDEN_PEER_IDS = frozenset({"__proto__", "constructor", "prototype", "toString", "valueOf"})
_is_junction = getattr(os.path, "isjunction", lambda _path: False)


# カードの枚数（発展カードは DEVS の順、資源は木土羊麦鉄の順）と、変えられる範囲。画面（catan_table.html の CARD_RANGE）と同じにする
STANDARD_CARDS = {"dev": [DEV_COUNTS[d] for d in DEVS], "bank": [BANK_INITIAL] * 5}
CARD_RANGE = {"dev": (0, 30), "bank": (10, 40)}


def card_counts(cards):
    """画面から届いたカードの枚数を確かめる。標準と同じなら None"""
    if cards is None:
        return None
    if not isinstance(cards, dict) or set(cards) != set(CARD_RANGE):
        raise ValueError("カードの枚数が正しくありません")
    for kind, (low, high) in CARD_RANGE.items():
        counts = cards[kind]
        if not isinstance(counts, list) or len(counts) != 5 or any(type(k) is not int or not low <= k <= high for k in counts):
            name = "発展カード" if kind == "dev" else "資源カード"
            raise ValueError(f"{name}は、1種類につき{low}〜{high}枚にしてください")
    return None if cards == STANDARD_CARDS else cards


# ============================================================ 行動の名前（"settle:12" など）と Action の対応
def moves(table):
    geo, index = table.log.geo, table.state.color_to_index
    out = {}
    for a in table.game.playable_actions:
        kind, v = a.action_type, a.value
        if kind == ActionType.BUILD_SETTLEMENT:
            key = f"settle:{geo.v[v]}"
        elif kind == ActionType.BUILD_CITY:
            key = f"city:{geo.v[v]}"
        elif kind == ActionType.BUILD_ROAD:
            key = f"road:{geo.edge(v)}"
        elif kind == ActionType.MOVE_ROBBER:
            key = f"robber:{geo.tile_id[v[0]]}:{-1 if v[1] is None else index[v[1]]}"
        elif kind == ActionType.DISCARD_RESOURCE:
            key = f"discard:{R[v]}"
        elif kind == ActionType.PLAY_MONOPOLY:
            key = f"mono:{R[v]}"
        elif kind == ActionType.PLAY_YEAR_OF_PLENTY:
            key = "yop:" + ":".join(str(R[r]) for r in v)
        elif kind == ActionType.MARITIME_TRADE:
            give = [r for r in v[:4] if r is not None]
            key = f"bank:{R[give[0]]}:{len(give)}:{R[v[4]]}"
        else:
            key = {
                ActionType.ROLL: "roll",
                ActionType.END_TURN: "end",
                ActionType.BUY_DEVELOPMENT_CARD: "dev",
                ActionType.PLAY_KNIGHT_CARD: "knight",
                ActionType.PLAY_ROAD_BUILDING: "roadbuild",
            }[kind]
        out[key] = a
    return out


# ============================================================ タイルのテーマ
def find_themes():
    """Resources の中の、タイルの画像が入ったフォルダを探す。{名前: {資源: 画像のファイル}}"""
    found = {}
    try:
        root = THEMES.resolve()
        if THEMES.is_symlink() or _is_junction(THEMES) or not THEMES.is_dir():
            return found
        for folder in sorted(THEMES.iterdir()):
            if folder.is_symlink() or _is_junction(folder) or not folder.is_dir():
                continue
            try:
                if not folder.resolve().is_relative_to(root):
                    continue
            except OSError:
                continue
            images = {}
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() not in IMAGE_TYPES:
                    continue
                if p.is_symlink() or _is_junction(p) or not p.is_file():
                    continue
                try:
                    if not p.resolve().is_relative_to(root) or p.stat().st_size > MAX_THEME_IMAGE_BYTES:
                        continue
                except OSError:
                    continue
                images[p.stem.lower()] = p
            # 単数形（forest.png など）や、前の名前（wood.png など）で作ったテーマも使えるようにする
            files = {r: images.get(t) or images.get(t.removesuffix("s")) or images.get(r) for t, r in TERRAINS.items()}
            files = {r: p for r, p in files.items() if p}
            if files:
                found[folder.name] = files
    except OSError:
        pass
    return found


def theme_view(name, files):
    """画像を描き直したら読み直すように、アドレスに更新日時を付ける"""
    urls = {}
    for r, path in files.items():
        try:
            urls[r] = f"/theme/{quote(name, safe='')}/{r}?v={path.stat().st_mtime_ns}"
        except OSError:
            pass
    return {"id": name, "files": urls}


# ============================================================ 思考時間
class Clock:
    """席ごとの思考時間（秒）。人は操作を待っている時間、AIは実際に計算した時間で、見せるための待ち時間は入れない

    turns は、その席のいちばん新しい自分の番の時間（まだ番がなければ None）。done は、終わった番の時間（番号ごと）"""

    def __init__(self, table):
        self.total, self.turns = [0.0] * table.n, [None] * table.n
        self.running, self.turn = [], None  # いま時間が進んでいる席、いまの番（番号, 席）
        self.done = {}
        self.at = time.monotonic()

    def times(self):
        """いままでの分を足した (番の時間, 合計)"""
        spent, turns, total = time.monotonic() - self.at, list(self.turns), list(self.total)
        for i in self.running:
            total[i] += spent
            if self.turn[1] == i:
                turns[i] += spent
        return turns, total

    def add(self, seat, spent):
        """AIが計算した時間を足す"""
        self.total[seat] += spent
        if self.turn[1] == seat:
            self.turns[seat] += spent

    def update(self, t, hold):
        """卓が変わるたびに呼ぶ。ここまでの時間を、待たれていた席に付ける"""
        self.turns, self.total = self.times()
        self.at = time.monotonic()
        turn = (t.log.turn, t.turn)
        if turn != self.turn:
            if self.turn and self.turn[0]:
                self.done[self.turn[0]] = round(self.turns[self.turn[1]], 1)
            self.turn, self.turns[t.turn] = turn, 0.0
        self.running = waiting_for(t, hold)


def waiting_for(t, hold):
    """操作を待たれている人の席。交渉の返事を待つあいだは、手番の人ではなく返事をする人"""
    if t.winner is not None:
        return []
    if t.is_ai(t.actor) and hold and not t.is_ai(hold[0]):
        return [hold[0]]  # AIの番に、人が提案を作っている
    asked = {q for o in t.open_offers() for q, r in o.replies.items() if r == "wait"}
    return sorted(q for q in asked or {t.actor} if not t.is_ai(q))


# ============================================================ 部屋（参加者と卓）
class Room:
    """画面からの操作はすべて lock を取ってから行う。変化があるたびに version を増やす"""

    def __init__(self):
        self.lock = threading.Condition()
        self.version = 1
        self.seats = []  # 参加者を待っている間の席 {"name", "ai", "token"}
        self.host_token = None
        self.table = None
        self.map = None  # 自分で作った盤（None ならランダム）
        self.pace = "normal"
        self.nego = True  # 交渉ありで遊ぶか
        self.open_hands = False  # 全員の資源カードが見える対局か
        self.cards = None  # カードの枚数を変えた対局なら、その枚数
        self.early_dev = False  # サイコロを振る前に発展カードを使える対局か
        self.free_knights = False  # 騎士を1ターンに何度でも使える対局か
        self.ai = None  # この盤で学習したAIで遊ぶなら、そのクラス
        self.hold = None  # (席, いつまで)
        self.hold_uses = {}  # (ターン番号, 手番席, 席) -> 回数
        self.clock = None  # 思考時間（対局中だけ）
        self.urls = []

    def changed(self):
        if self.table:
            t = self.table
            if self.hold and (
                t.winner is not None
                or t.state.is_initial_build_phase
                or not t.is_ai(t.turn)
                or self.hold[0] == t.turn
                or time.monotonic() > self.hold[1]
            ):
                self.hold = None
            turn_key = (t.log.turn if t.log else 0, t.turn)
            if self.hold_uses:
                self.hold_uses = {k: v for k, v in self.hold_uses.items() if k[:2] == turn_key}
            self.clock.update(t, self.hold)
        self.version += 1
        self.lock.notify_all()

    def seat_of(self, token):
        if not isinstance(token, str) or not token or len(token) > 128:
            return None
        seats = self.table.seats if self.table else self.seats
        for i, s in enumerate(seats):
            st = s.get("token")
            if st and secrets.compare_digest(st, token):
                return i
        return None

    def new(self, body):
        cards = card_counts(body.get("cards"))
        kinds = body.get("seats")
        if not isinstance(kinds, list) or not 3 <= len(kinds) <= 4 or not all(k in ("human", "ai") for k in kinds):
            raise ValueError("3人か4人で遊べます")
        board = body.get("board")
        if board is not None and not isinstance(board, dict):
            raise ValueError("盤の配置が正しくありません")
        pace = body.get("pace")
        if pace is not None and pace not in PACE:
            raise ValueError("AIの速さが正しくありません")
        nego_raw = body.get("nego")
        if nego_raw is not None and type(nego_raw) is not bool:
            raise ValueError("操作の内容が正しくありません")
        open_raw = body.get("open")
        if open_raw is not None and type(open_raw) is not bool:
            raise ValueError("操作の内容が正しくありません")
        early_raw = body.get("early")
        if early_raw is not None and type(early_raw) is not bool:
            raise ValueError("操作の内容が正しくありません")
        knights_raw = body.get("freeKnights")
        if knights_raw is not None and type(knights_raw) is not bool:
            raise ValueError("操作の内容が正しくありません")
        learned = body.get("learned")
        if learned is not None and type(learned) is not bool:
            raise ValueError("操作の内容が正しくありません")
        catan_map = custom_map(board.get("tiles"), board.get("ports")) if board is not None else None
        ai = None
        if learned:
            ai = board_ai(encode(board["tiles"], board["ports"])) if board is not None else None
            if ai is None or len(kinds) != LEARNED_PLAYERS:
                raise ValueError("学習したAIは、学習した盤の4人戦でだけ選べます")
        seats, bots = [], 0
        for kind in kinds:
            if kind == "ai":
                seats.append({"name": (LEARNED_NAMES if ai else AI_NAMES)[bots], "ai": True, "token": None})
                bots += 1
            else:
                seats.append({"name": None, "ai": False, "token": None})
        token = None
        mine = next((s for s in seats if not s["ai"]), None)
        if mine:
            token = secrets.token_urlsafe(16)
            mine.update(name=clean_name(body.get("name"), seats), token=token)
        self.pace = pace if pace in PACE else "normal"
        self.nego = nego_raw is not False
        self.open_hands = open_raw is True
        self.cards = cards
        self.early_dev = early_raw is True
        self.free_knights = knights_raw is True
        self.ai = ai
        self.host_token = token
        self.table, self.seats, self.hold, self.hold_uses, self.map = None, seats, None, {}, catan_map
        self.start_if_ready()
        self.changed()
        return {"token": token}

    def join(self, body):
        if self.table or not self.seats:
            raise ValueError("いま参加できる席はありません")
        seat = next((s for s in self.seats if not s["ai"] and not s["token"]), None)
        if seat is None:
            raise ValueError("席がいっぱいです")
        name = clean_name(body.get("name"), self.seats)
        token = secrets.token_urlsafe(16)
        seat.update(name=name, token=token)
        self.start_if_ready()
        self.changed()
        return {"token": token}

    def leave(self, token):
        if self.table is not None or not isinstance(token, str) or not token or len(token) > 128:
            return False
        if self.host_token and secrets.compare_digest(self.host_token, token):
            return False
        for s in self.seats:
            st = s.get("token")
            if not s["ai"] and st and secrets.compare_digest(st, token):
                s.update(name=None, token=None)
                self.changed()
                return True
        return False

    def p2p_views(self, tokens):
        if not isinstance(tokens, dict) or len(tokens) > 16:
            raise ValueError("トークンの指定が正しくありません")
        views = {}
        for pid, tok in tokens.items():
            if not isinstance(pid, str) or not 1 <= len(pid) <= 64 or pid in _FORBIDDEN_PEER_IDS:
                raise ValueError("トークンの指定が正しくありません")
            safe_tok = tok if isinstance(tok, str) and 0 < len(tok) <= 128 else None
            if safe_tok and self.host_token and secrets.compare_digest(self.host_token, safe_tok):
                safe_tok = None
            views[pid] = self.view(safe_tok, host=False)
        return {"version": self.version, "views": views}

    def start_if_ready(self):
        if all(s["ai"] or s["token"] for s in self.seats):
            self.table = Table(
                self.seats, catan_map=self.map, nego=self.nego, open_hands=self.open_hands, cards=self.cards,
                early_dev=self.early_dev, free_knights=self.free_knights, ai=self.ai,
            )  # fmt: skip
            data = self.table.log.data
            data["boardCode"] = encode([[t["r"], t["n"]] for t in data["tiles"]], data["ports"])
            self.clock = Clock(self.table)
            print(f"対局を始めました。記録: {self.table.log.path}")

    # ---- 参加者の操作
    def act(self, seat, body):
        t = self.table
        if t is None:
            raise ValueError("対局が始まっていません")
        what = body.get("do")
        if what == "move":
            if seat != t.actor:
                raise ValueError("いまはあなたの番ではありません")
            key = body.get("key")
            if not isinstance(key, str) or len(key) > 32:
                raise ValueError("いまはできない行動です")
            action = moves(t).get(key)
            if action is None:
                raise ValueError("いまはできない行動です")
            t.play(action)
        elif what == "offer":
            parent_id = body.get("parent")
            parent = t.find(strict_int(parent_id, "この提案は、もう終わっています")) if parent_id is not None else None
            t.propose(seat, ints(body["to"], max_len=4), ints(body["give"], 5), ints(body["get"], 5), parent)
            if self.hold and self.hold[0] == seat:
                self.hold = None
        elif what == "reply":
            offer = t.find(strict_int(body["id"], "この提案は、もう終わっています"))
            t.reply(seat, offer, strict_bool(body["yes"]), "human")
            if self.hold and self.hold[0] == seat:
                self.hold = None
        elif what == "confirm":
            offer = t.find(strict_int(body["id"], "この提案は、もう終わっています"))
            t.confirm(seat, offer, strict_int(body["partner"], "その相手とは成立させられません"))
        elif what == "withdraw":
            offer = t.find(strict_int(body["id"], "この提案は、もう終わっています"))
            t.withdraw(seat, offer)
        elif what == "hold":
            if not t.nego:
                raise ValueError("この対局は交渉なしです")
            on = strict_bool(body.get("on"))
            if t.winner is not None or t.state.is_initial_build_phase or not t.is_ai(t.turn) or seat == t.turn:
                raise ValueError("いまは待ったできません")
            now = time.monotonic()
            if self.hold and now > self.hold[1]:
                self.hold = None
            if on:
                if self.hold is not None:
                    if self.hold[0] != seat:
                        raise ValueError("ほかの人が交渉を考えています")
                else:
                    use_key = (t.log.turn if t.log else 0, t.turn, seat)
                    if self.hold_uses.get(use_key, 0) >= MAX_HOLDS_PER_TURN:
                        raise ValueError("このターンの待った回数が上限に達しました")
                    self.hold_uses[use_key] = self.hold_uses.get(use_key, 0) + 1
                    self.hold = (seat, now + HOLD_SECONDS)
            else:
                if self.hold is not None and self.hold[0] != seat:
                    raise ValueError("ほかの人の待ったは解除できません")
                self.hold = None
        else:
            raise ValueError("分からない操作です")
        self.changed()

    def replace(self, i):
        t = self.table
        if type(i) is not int or t is None or not 0 <= i < t.n or t.is_ai(i):
            raise ValueError("AIに代われる席ではありません")
        t.replace_with_ai(i, f"{t.seats[i]['name']}（AI）")
        t.seats[i]["token"] = None
        if self.hold and self.hold[0] == i:
            self.hold = None
        self.changed()

    def set_pace(self, pace):
        if pace not in PACE:
            raise ValueError("AIの速さが正しくありません")
        if pace != self.pace:
            self.pace = pace
            self.changed()  # 待っている途中のAIも、新しい速さで待ち直す

    # ---- 画面に送る内容
    def view(self, token, host):
        me = self.seat_of(token)
        base = {"version": self.version, "host": host, "me": me, "pace": self.pace, "nego": self.nego}
        base["open"] = self.open_hands
        base["cards"] = self.cards or STANDARD_CARDS
        base["early"] = self.early_dev
        base["freeKnights"] = self.free_knights
        base["learnedAi"] = self.ai is not None
        base["themes"] = [theme_view(name, files) for name, files in find_themes().items()]
        if host:
            base.update(urls=self.urls, frame=frame_view(), learned=learned_boards())
        if self.table is None:
            seats = [{"name": s["name"], "ai": s["ai"], "ready": bool(s["ai"] or s["token"])} for s in self.seats]
            return {**base, "phase": "lobby", "seats": seats}
        view = table_view(self.table, me, self.hold)
        for p, turn, total in zip(view["players"], *self.clock.times()):
            p["time"] = [None if turn is None else round(turn, 1), round(total, 1)]
        for e in view["events"]:
            if e["type"] == "end":
                e["sec"] = self.clock.done.get(e["turn"])
        return {**base, **view, "clock": self.clock.running}

    # ---- AIを動かす
    def run_bots(self):
        errors = 0
        while True:
            with self.lock:
                try:
                    self.bot_turn()
                    errors = 0
                except Exception:
                    errors += 1
                    traceback.print_exc()
                    self.lock.wait(min(30.0, 2.0 ** min(errors, 5)))

    def bot_turn(self):
        t = self.table
        if self.hold and time.monotonic() > self.hold[1]:
            self.hold = None
            self.changed()
        kind = t.ai_step(act=False) if t else None
        if kind is None:
            self.lock.wait()
            return
        if self.hold and kind != "reply":
            self.lock.wait(max(0.05, self.hold[1] - time.monotonic()))
            return
        delay = {"reply": 0.5, "discard": 0.15, "choose": 1.2}.get(kind, 1.0) * PACE[self.pace]
        due, version = time.monotonic() + delay, self.version
        while (left := due - time.monotonic()) > 0:
            self.lock.wait(left)
            if self.version != version or self.table is not t:
                return  # 状況が変わったので、最初から見直す
        start = time.monotonic()
        if t.ai_step():
            self.clock.add(t.thinker, time.monotonic() - start)
            self.changed()


def strict_int(value, message="操作の内容が正しくありません"):
    if type(value) is not int:
        raise ValueError(message)
    return value


def strict_bool(value, message="操作の内容が正しくありません"):
    if type(value) is not bool:
        raise ValueError(message)
    return value


def clean_name(name, seats):
    if name is not None and not isinstance(name, str):
        raise ValueError("名前の指定が正しくありません")
    cleaned = "".join(ch for ch in (name or "") if unicodedata.category(ch) not in ("Cc", "Cf"))
    name = " ".join(cleaned.split())[:12] or "プレイヤー"
    used = {s["name"] for s in seats}
    if name not in used:
        return name
    return next(f"{name}{k}" for k in range(2, 9) if f"{name}{k}" not in used)


def ints(values, size=None, max_len=None):
    if not isinstance(values, list) or (size is not None and len(values) != size) or (max_len is not None and len(values) > max_len):
        raise ValueError("枚数が正しくありません")
    if any(type(v) is not int for v in values):
        raise ValueError("枚数が正しくありません")
    return values


def hide(event, me, open_hands=False):
    """ほかの人に見えないこと（奪ったカードの種類、引いた発展カード、手札）を消す。手札公開なら、奪ったカードは残す"""
    e = {k: v for k, v in event.items() if k != "at"}
    if e["type"] == "robber" and not open_hands and me not in (e["actor"], e["victim"]):
        e.pop("res", None)
    if e["type"] == "buy_dev" and me != e["actor"]:
        e.pop("card", None)
    if e["type"] == "adjust":
        e.pop("set", None)
    return e


def frame_view():
    """盤を作る画面に必要な、タイルと港の位置"""
    return {
        "tiles": [[row, col] for row, col, _, _ in FRAME.tiles],
        "nodes": [[FRAME.v[n] for n in nodes] for _, _, _, nodes in FRAME.tiles],
        "edges": FRAME.edges,
        "ports": {str(e): None for e in FRAME.ports},
    }


def table_view(t, me, hold):
    state, ps, data = t.state, t.state.player_state, t.log.data
    over = t.winner is not None
    watching = all(s["ai"] for s in t.seats)  # AIだけの対局は、全員の手札を見せる
    players = []
    for i, s in enumerate(t.seats):
        color = state.colors[i]
        devs = [ps[f"P{i}_{d}_IN_HAND"] for d in DEVS]
        p = {
            "name": s["name"], "ai": s["ai"], "color": COLORS[color.value][1],
            "vp": ps[f"P{i}_VICTORY_POINTS"], "cards": sum(t.hand(i)), "devs": sum(devs),
            "knights": ps[f"P{i}_PLAYED_KNIGHT"], "road": ps[f"P{i}_LONGEST_ROAD_LENGTH"],
            "hasRoad": ps[f"P{i}_HAS_ROAD"], "hasArmy": ps[f"P{i}_HAS_ARMY"],
        }  # fmt: skip
        if over or watching or i == me:
            p.update(hand=t.hand(i), dev=devs, vp=ps[f"P{i}_ACTUAL_VICTORY_POINTS"])
        elif t.open_hands:
            p.update(hand=t.hand(i))  # 発展カードと、勝利点カードの点は隠したまま
        players.append(p)
    index = state.color_to_index
    geo = t.log.geo
    buildings = [
        [geo.v[n], index[c], "c" if kind == "CITY" else "s"]
        for n, (c, kind) in state.board.buildings.items()
    ]
    roads = {geo.edge(e): index[c] for e, c in state.board.roads.items()}
    offers = [
        {
            "id": o.id, "frm": o.frm, "to": o.to, "give": o.give, "get": o.get, "status": o.status,
            "replies": {str(q): r for q, r in o.replies.items()},
            "notes": {str(q): r for q, r in o.notes.items()},
            "parent": o.parent.id if o.parent else None, "partner": o.partner,
        }
        for o in t.offers
    ]  # fmt: skip
    if state.is_initial_build_phase:
        phase = "setup"
    elif state.is_road_building:
        phase = "roads"
    else:
        phase = {ActionPrompt.DISCARD: "discard", ActionPrompt.MOVE_ROBBER: "robber"}.get(
            state.current_prompt, "turn"
        )
    mine = me is not None and me == t.actor and not over
    view = {
        "phase": "over" if over else phase,
        "game": data["id"],
        "winner": t.winner,
        "turn": t.turn,
        "actor": t.actor,
        "rolled": bool(ps[f"P{t.turn}_HAS_ROLLED"]),
        "playedKnight": bool(ps[f"P{t.turn}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"]),
        "dice": t.dice,
        "canTrade": t.can_trade(),
        "players": players,
        "tiles": [[row, col, tile["r"], tile["n"]] for (row, col, _, _), tile in zip(geo.tiles, data["tiles"])],
        "nodes": [[geo.v[n] for n in nodes] for _, _, _, nodes in geo.tiles],
        "edges": geo.edges,
        "ports": data["ports"],
        "code": data["boardCode"],
        "robber": geo.tile_id[state.board.robber_coordinate],
        "buildings": buildings,
        "roads": sorted(roads.items()),
        "bank": state.resource_freqdeck,
        "deck": len(state.development_listdeck),
        "moves": sorted(moves(t)) if mine else [],
        "discard": state.discard_counts[me] if me is not None else 0,
        "free": state.free_roads_available,
        "offers": offers,
        "hold": hold[0] if hold else None,
        "events": [hide(e, None if watching else me, t.open_hands) if not (over or watching) else
                   {k: v for k, v in e.items() if k not in ("at", "set")} for e in data["events"][-60:]],
        "eventCount": len(data["events"]),
        "turnNumber": t.log.turn,
        "file": t.log.path.name,
    }  # fmt: skip
    return view


# ============================================================ サーバー
ROOM = Room()


class RateLimiter:
    """IPごとの簡易レート制限（スライドウィンドウ）"""

    def __init__(self, max_clients=512):
        self.lock = threading.Lock()
        self.buckets = {}
        self.max_clients = max_clients

    def allow(self, key, limit, window):
        now = time.monotonic()
        with self.lock:
            if len(self.buckets) >= self.max_clients and key not in self.buckets:
                stale = [k for k, q in self.buckets.items() if not q or now - q[-1] > 60]
                for k in stale:
                    del self.buckets[k]
                if len(self.buckets) >= self.max_clients:
                    del self.buckets[next(iter(self.buckets))]
            q = self.buckets.setdefault(key, deque())
            cutoff = now - window
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True


class PollerGuard:
    """同時ロングポーリング数の上限管理"""

    def __init__(self, total_limit=MAX_POLLERS, per_ip_limit=MAX_POLLERS_PER_IP):
        self.lock = threading.Lock()
        self.total = 0
        self.per_ip = {}
        self.total_limit = total_limit
        self.per_ip_limit = per_ip_limit

    def acquire(self, ip):
        with self.lock:
            if self.total >= self.total_limit or self.per_ip.get(ip, 0) >= self.per_ip_limit:
                return False
            self.total += 1
            self.per_ip[ip] = self.per_ip.get(ip, 0) + 1
            return True

    def release(self, ip):
        with self.lock:
            self.total = max(0, self.total - 1)
            left = self.per_ip.get(ip, 0) - 1
            if left <= 0:
                self.per_ip.pop(ip, None)
            else:
                self.per_ip[ip] = left


RATE_LIMITER = RateLimiter()
POLLER_GUARD = PollerGuard()


def parse_host_header(raw):
    """Host ヘッダを検証して (正規化ホスト, ポートまたはNone) を返す。不正なら None"""
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if not raw or len(raw) > 255 or any(ch.isspace() or ord(ch) < 32 for ch in raw):
        return None
    if raw.startswith("["):
        end = raw.find("]")
        if end < 2:
            return None
        host = raw[1:end]
        rest = raw[end + 1 :]
        port = None
        if rest:
            if not rest.startswith(":"):
                return None
            port_s = rest[1:]
            if not port_s.isdigit() or port_s.startswith("0") or not 1 <= int(port_s) <= 65535:
                return None
            port = int(port_s)
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            return None
        if ip.version != 6:
            return None
        return (f"[{host.lower()}]", port)
    if raw.count(":") > 1:
        return None
    host, sep, port_s = raw.partition(":")
    port = None
    if sep:
        if not port_s.isdigit() or port_s.startswith("0") or not 1 <= int(port_s) <= 65535:
            return None
        port = int(port_s)
    host_l = host.lower()
    if host_l == "localhost":
        return ("localhost", port)
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    if ip.version != 4:
        return None
    return (host, port)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = SOCKET_TIMEOUT

    def log_message(self, *args):
        pass

    def send(self, data, status=200, kind="application/json", extra=()):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def send_image(self, path):
        try:
            if path.is_symlink() or _is_junction(path) or not path.is_file():
                return self.send({"error": "not found"}, 404)
            if path.stat().st_size > MAX_THEME_IMAGE_BYTES:
                return self.send({"error": "not found"}, 404)
            data = path.read_bytes()
        except OSError:
            return self.send({"error": "not found"}, 404)
        self.send_response(200)
        self.send_header("Content-Type", IMAGE_TYPES[path.suffix.lower()])
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, max-age=86400")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(data)

    def safely(self, fn):
        try:
            if not self.known_host():
                self.close_connection = True
                return self.send({"error": "このアドレスでは開けません"}, 403)
            fn()
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except (ValueError, KeyError, TypeError, RecursionError) as error:
            text = str(error) if type(error) is ValueError else "操作の内容が正しくありません"
            self.send({"error": text}, 400)
        except Exception:
            traceback.print_exc()
            self.send({"error": "サーバーでエラーが起きました（PowerShellの画面に内容が出ています）"}, 500)

    def known_host(self):
        """ほかのサイトがブラウザ経由で操作できないように、IPアドレスか localhost だけ受け付ける"""
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1:
            return False
        return parse_host_header(hosts[0]) is not None

    def same_origin(self, allow_none_fetch_site=False):
        """Origin / Referer / Sec-Fetch-Site が同一オリジンか確かめる"""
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

    def req_token(self):
        tok = self.headers.get("X-Catan-Token")
        return tok if isinstance(tok, str) and 0 < len(tok) <= 128 else None

    def is_host(self):
        return ipaddress.ip_address(self.client_address[0]).is_loopback

    def do_GET(self):
        self.safely(self.get)

    def do_POST(self):
        self.safely(self.post)

    def get(self):
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/":
            csp = (
                "default-src 'self'; connect-src 'self' wss: ws://localhost:* ws://127.0.0.1:*; "
                "img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
                "script-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
            )
            return self.send(PAGE.read_bytes(), kind="text/html", extra=[("Content-Security-Policy", csp)])
        if url.path.startswith("/theme/"):
            # find_themes() で見つけた画像だけを返す（ほかのファイルは読めない）
            name, _, r = url.path.removeprefix("/theme/").partition("/")
            path = find_themes().get(unquote(name), {}).get(r)
            if path is None:
                return self.send({"error": "not found"}, 404)
            return self.send_image(path)
        if url.path == "/api/state":
            if not self.same_origin(allow_none_fetch_site=False):
                return self.send({"error": "forbidden"}, 403)
            since_raw = query.get("since", "0")
            if not isinstance(since_raw, str) or not since_raw.isdigit() or len(since_raw) > 12:
                raise ValueError("操作の内容が正しくありません")
            since, until = int(since_raw), time.monotonic() + 20
            ip = self.client_address[0]
            if not POLLER_GUARD.acquire(ip):
                return self.send({"error": "接続が多すぎます。少し待ってください"}, 429)
            try:
                tok = self.req_token()
                with ROOM.lock:
                    while ROOM.version == since and (left := until - time.monotonic()) > 0:
                        ROOM.lock.wait(left)
                    view = ROOM.view(tok, self.is_host())
                return self.send(view)
            finally:
                POLLER_GUARD.release(ip)
        if url.path == "/api/log":
            if not self.same_origin(allow_none_fetch_site=True):
                return self.send({"error": "forbidden"}, 403)
            tok = self.req_token()
            with ROOM.lock:
                t = ROOM.table
                if t is None or t.winner is None:
                    raise ValueError("記録は、対局が終わってから保存できます")
                watching = all(s["ai"] for s in t.seats)
                if not self.is_host() and not watching and ROOM.seat_of(tok) is None:
                    return self.send({"error": "この対局の参加者だけ記録を保存できます"}, 403)
                path = t.log.path
            try:
                data = path.read_bytes()
            except OSError:
                return self.send({"error": "記録ファイルが見つかりません"}, 404)
            name = f'attachment; filename="{path.name}"'
            return self.send(data, extra=[("Content-Disposition", name)])
        self.send({"error": "not found"}, 404)

    def post(self):
        ip = self.client_address[0]
        path = urlparse(self.path).path
        limit = 240 if self.is_host() else 60
        if not RATE_LIMITER.allow(("post", ip), limit, 1.0):
            self.close_connection = True
            return self.send({"error": "操作が速すぎます。少し待ってください"}, 429)
        if path == "/api/join" and not self.is_host() and not RATE_LIMITER.allow(("join", ip), 10, 10.0):
            self.close_connection = True
            return self.send({"error": "少し待ってからやり直してください"}, 429)
        if not self.same_origin(allow_none_fetch_site=False):
            self.close_connection = True
            return self.send({"error": "forbidden"}, 403)
        if self.headers.get("Transfer-Encoding") is not None:
            self.close_connection = True
            return self.send({"error": "操作の内容が正しくありません"}, 400)
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self.close_connection = True
            return self.send({"error": "操作の内容が正しくありません"}, 415)
        cl_headers = self.headers.get_all("Content-Length") or []
        if len(cl_headers) != 1:
            self.close_connection = True
            return self.send({"error": "操作の内容が正しくありません"}, 400)
        raw_len = cl_headers[0].strip()
        if not raw_len.isdigit() or len(raw_len) > 10:
            self.close_connection = True
            return self.send({"error": "操作の内容が正しくありません"}, 400)
        size = int(raw_len)
        if size <= 0 or size > MAX_BODY_BYTES:
            self.close_connection = True
            return self.send(
                {"error": "操作の内容が正しくありません" if size <= 0 else "大きすぎます"},
                400 if size <= 0 else 413,
            )
        raw = self.rfile.read(size)
        if len(raw) != size:
            self.close_connection = True
            return self.send({"error": "操作の内容が正しくありません"}, 400)
        body = json.loads(raw)
        if not isinstance(body, dict):
            raise ValueError("操作の内容が正しくありません")
        with ROOM.lock:
            if path in ("/api/new", "/api/board", "/api/replace", "/api/p2p/views") and not self.is_host():
                raise ValueError("この操作は、サーバーを動かしているPCからだけできます")
            if path == "/api/board":  # 盤コードと配置の変換だけ。対局は変わらない
                return self.send(read_board(body))
            if path == "/api/new":
                return self.send(ROOM.new(body))
            if path == "/api/replace":
                ROOM.replace(strict_int(body["seat"], "AIに代われる席ではありません"))
                return self.send({"ok": True})
            if path == "/api/pace":  # 全員に効くので、対局している人か、サーバーを動かしているPCだけ
                if ROOM.seat_of(body.get("token")) is None and not self.is_host():
                    raise ValueError("この対局に参加していません")
                ROOM.set_pace(body.get("pace"))
                return self.send({"ok": True})
            if path == "/api/p2p/views":
                return self.send(ROOM.p2p_views(body.get("tokens")))
            if path == "/api/join":
                return self.send(ROOM.join(body))
            if path == "/api/leave":
                return self.send({"ok": ROOM.leave(body.get("token"))})
            if path == "/api/act":
                seat = ROOM.seat_of(body.get("token"))
                if seat is None:
                    raise ValueError("この対局に参加していません")
                ROOM.act(seat, body)
                return self.send({"ok": True})
        self.send({"error": "not found"}, 404)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # Windowsでは、使用中のポートを二重に開けてしまうのを防ぐ
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, server_address, RequestHandlerClass, max_connections=MAX_CONNECTIONS):
        self._conn_sem = threading.BoundedSemaphore(max_connections)
        super().__init__(server_address, RequestHandlerClass)

    def server_bind(self):
        # --lan の有無が違っても、同じポートで2つ目を動かさない
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def process_request(self, request, client_address):
        if not self._conn_sem.acquire(blocking=False):
            try:
                request.settimeout(0.05)
                try:
                    request.recv(4096)
                except OSError:
                    pass
                request.settimeout(0.2)
                body = b'{"error":"server busy"}'
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json; charset=utf-8\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + body
                )
            except OSError:
                pass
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


def lan_urls():
    found = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # 実際には何も送らない。使われるアドレスを調べるだけ
            found.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        found.update(a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    return [f"http://{ip}:{PORT}" for ip in sorted(found) if not ip.startswith("127.")]


def main():
    lan = "--lan" in sys.argv
    url = f"http://localhost:{PORT}"
    try:
        server = Server(("0.0.0.0" if lan else "127.0.0.1", PORT), Handler)
    except OSError:
        print(f"ポート{PORT}が使えません。すでに play_catan.py が動いていないか確かめてください")
        sys.exit(1)  # start_host.bat の画面を、理由を読めるように開いたままにする
    ROOM.urls = lan_urls() if lan else []
    print(f"{url} を開いてください（終わるときは Ctrl+C）")
    if lan:
        print("注意: --lan は暗号化なしの HTTP です。信頼できるプライベートWi-Fiでのみ使用し、インターネットへ公開しないでください")
    for u in ROOM.urls:
        print(f"ほかの人が開くアドレス: {u}")
    print(f"対局の記録の保存先: {LOG_DIR}")
    threading.Thread(target=ROOM.run_bots, daemon=True).start()
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("終了しました")


if __name__ == "__main__":
    main()
