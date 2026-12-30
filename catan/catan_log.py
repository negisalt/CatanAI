"""Catanatronの対局を「カタン対局記録」と同じ形式（catan-log/1）のJSONで保存する

- play_negibot.py で遊ぶと自動で使われる。
- AI同士の対戦を保存するときは、catanatron-play に --accumulator catan_log を付ける。

記録アプリとの違い
- 盗賊で奪った資源は、相手同士の分も種類まで残す（見ていた人ではなくプログラムが記録するため）。
- buy_dev に、引いたカードの種類 card を足してある（記録アプリと再生アプリでは使われない）。
"""

import json
import math
import os
import secrets
import string
import sys
import tempfile
from datetime import datetime
from pathlib import Path

# catanatron-play や play_negibot.py から使うときは Catanatron の、対局の画面（play_catan.py）では自作の catan_engine の型を使う
if "catanatron" in sys.modules:
    from catanatron import ActionType
    from catanatron.cli.simulation_accumulator import SimulationAccumulator
    from catanatron.models.enums import RESOURCES, NodeRef
    from catanatron.models.map import PORT_DIRECTION_TO_NODEREFS
else:
    from catan_engine import PORT_DIRECTION_TO_NODEREFS, RESOURCES, ActionType, NodeRef

    SimulationAccumulator = object

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
COLORS = {
    "RED": ("赤", "#d93a2b"),
    "BLUE": ("青", "#2a64c9"),
    "ORANGE": ("オレンジ", "#f08a1c"),
    "WHITE": ("白", "#f4f4f4"),
}
ROWS = (3, 4, 5, 4, 3)
# 記録アプリの頂点の並び（右上から時計回り）
CORNERS = ("NORTHEAST", "SOUTHEAST", "SOUTH", "SOUTHWEST", "NORTHWEST", "NORTH")


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def res(name):
    return name.lower()


def bag(cards):
    out = {}
    for c in cards:
        if c is not None:
            out[res(c)] = out.get(res(c), 0) + 1
    return out


class Geometry:
    """Catanatronのタイル・頂点・辺を、記録アプリの番号（T・V・E）に対応させる"""

    def __init__(self, catan_map):
        spots = []  # (行, 列, 座標, 中心x, 中心y)
        for coord in catan_map.land_tiles:
            x, y, z = coord
            row = z + 2
            col = round((x - y) / 2 + (ROWS[row] - 1) / 2)
            spots.append((row, col, coord))
        spots.sort()
        self.tiles, self.tile_id = [], {}
        where = {}  # Catanatronの頂点 -> 位置
        for i, (row, col, coord) in enumerate(spots, 1):
            tile = catan_map.land_tiles[coord]
            cx, cy = (col - (ROWS[row] - 1) / 2) * math.sqrt(3), row * 1.5
            nodes = []
            for k, corner in enumerate(CORNERS):
                angle = math.radians(60 * k - 30)
                node = tile.nodes[NodeRef[corner]]
                where[node] = (cx + math.cos(angle), cy + math.sin(angle))
                nodes.append(node)
            self.tile_id[coord] = i
            self.tiles.append((row, col, tile, nodes))
        order = sorted(where, key=lambda n: (round(where[n][1] * 100), round(where[n][0] * 100)))
        self.v = {n: i for i, n in enumerate(order, 1)}

        edges = {}
        for t, (_, _, _, nodes) in enumerate(self.tiles, 1):
            for a, b in zip(nodes, nodes[1:] + nodes[:1]):
                edges.setdefault(tuple(sorted((self.v[a], self.v[b]))), []).append(t)
        at = {self.v[n]: p for n, p in where.items()}
        mid = {e: [(at[e[0]][k] + at[e[1]][k]) / 2 for k in (0, 1)] for e in edges}
        self.edges = sorted(edges, key=lambda e: (round(mid[e][1] * 100), round(mid[e][0], 6)))
        self.edge_tiles = edges
        self.e = {e: i for i, e in enumerate(self.edges, 1)}
        self.ports = {}
        for port in catan_map.ports_by_id.values():
            a, b = (port.nodes[r] for r in PORT_DIRECTION_TO_NODEREFS[port.direction])
            self.ports[self.edge((a, b))] = "any" if port.resource is None else res(port.resource)

    def edge(self, nodes):
        return self.e[tuple(sorted(self.v[n] for n in nodes))]

    def board(self):
        return [
            {"r": "desert" if t.resource is None else res(t.resource), "n": t.number}
            for _, _, t, _ in self.tiles
        ]

    def to_json(self):
        nv = len(self.v)
        neighbors = {v: [] for v in range(1, nv + 1)}
        for a, b in self.edges:
            neighbors[a].append(b)
            neighbors[b].append(a)
        tiles_of = {v: [] for v in range(1, nv + 1)}
        tiles = []
        for i, ((row, col, _, nodes), t) in enumerate(zip(self.tiles, self.board()), 1):
            for n in nodes:
                tiles_of[self.v[n]].append(i)
            tiles.append(
                {"id": i, "row": row, "col": col, "resource": t["r"], "number": t["n"],
                 "vertices": [self.v[n] for n in nodes]}
            )  # fmt: skip
        return {
            "tiles": tiles,
            "vertices": [
                {"id": v, "tiles": tiles_of[v], "neighbors": neighbors[v]}
                for v in range(1, nv + 1)
            ],
            "edges": [
                {"id": i, "vertices": list(e), "coast": len(self.edge_tiles[e]) == 1,
                 "port": self.ports.get(i)}
                for i, e in enumerate(self.edges, 1)
            ],
        }  # fmt: skip


class GameLog:
    """1局分の記録。行動が進むたびに update(game) を呼ぶ"""

    def __init__(self, game, names, title):
        state = game.state
        self.geo = Geometry(state.board.map)
        self.done = 0
        self.turn, self.cur, self.setup_roads = 0, 0, 0
        self.n = len(state.colors)
        self.order = list(range(self.n)) + list(range(self.n - 1, -1, -1))
        self.knight = False
        self.free = 0
        self.discards = {}
        self.finished = False
        self.bank = list(state.resource_freqdeck)  # 直前の銀行の残り
        started = datetime.now()
        alphabet = string.ascii_lowercase + string.digits
        code = "".join(secrets.choice(alphabet) for _ in range(8))
        self.path = LOG_DIR / f"catan_{started:%Y%m%d_%H%M%S}_{code[:4]}.json"
        self.data = {
            "format": "catan-log/1",
            "id": code,
            "name": f"{started:%Y-%m-%d %H:%M} {title}",
            "created": now(),
            "updatedAt": now(),
            "layout": "base",
            "started": True,
            "mode": "watch",
            "me": None,
            "players": [
                {"name": names[c], "color": COLORS[c.value][1]} for c in state.colors
            ],
            "tiles": self.geo.board(),
            "ports": {str(k): v for k, v in sorted(self.geo.ports.items())},
            "events": [],
        }

    @staticmethod
    def supports(game):
        return len(game.state.board.map.land_tiles) == sum(ROWS)

    def add(self, kind, actor, **fields):
        self.data["events"].append(
            {"type": kind, "actor": actor, **fields, "at": now(), "turn": self.turn, "cur": self.cur}
        )

    def update(self, game):
        """まだ書いていない行動を記録に足す"""
        records = game.state.action_records
        while self.done < len(records):
            action, result = records[self.done]
            self.done += 1
            self.record(game, action, result)
        self.bank = list(game.state.resource_freqdeck)
        winner = game.winning_color()
        if winner is not None and not self.finished:
            self.finished = True
            self.finish(game, winner)

    def flush_discards(self):
        for p, cards in self.discards.items():
            self.add("discard", p, res=bag(cards))
        self.discards = {}

    def record(self, game, action, result):
        state = game.state
        p = state.color_to_index[action.color]
        kind, value = action.action_type, action.value
        if kind == ActionType.DISCARD_RESOURCE:
            self.discards.setdefault(p, []).append(value)
            return
        self.flush_discards()

        if kind == ActionType.BUILD_SETTLEMENT:
            self.add("settle", p, v=self.geo.v[value])
        elif kind == ActionType.BUILD_CITY:
            self.add("city", p, v=self.geo.v[value])
        elif kind == ActionType.BUILD_ROAD:
            self.add("road", p, e=self.geo.edge(value), free=self.free > 0)
            self.free = max(0, self.free - 1)
            if self.turn == 0:
                self.setup_roads += 1
                if self.setup_roads == 2 * self.n:
                    self.turn, self.cur = 1, 0
                else:
                    self.cur = self.order[self.setup_roads]
        elif kind == ActionType.ROLL:
            self.add("roll", p, n=sum(result))
            self.fix_shortage(game, sum(result))
        elif kind == ActionType.PLAY_KNIGHT_CARD:
            self.knight = True  # 盗賊の移動とまとめて1つの記録にする
        elif kind == ActionType.MOVE_ROBBER:
            coord, victim = value
            stolen = {} if victim is None else {"res": res(result)}
            self.add(
                "robber", p, tile=self.geo.tile_id[coord], via="knight" if self.knight else "7",
                victim=-1 if victim is None else state.color_to_index[victim], **stolen,
            )  # fmt: skip
            self.knight = False
        elif kind == ActionType.BUY_DEVELOPMENT_CARD:
            self.add("buy_dev", p, card=res(result))
        elif kind == ActionType.PLAY_YEAR_OF_PLENTY:
            self.add("yop", p, gain=bag(value))
        elif kind == ActionType.PLAY_MONOPOLY:
            self.add("mono", p, res=res(value))
        elif kind == ActionType.PLAY_ROAD_BUILDING:
            self.add("roadbuild", p)
            self.free = 2
        elif kind == ActionType.MARITIME_TRADE:
            give = [c for c in value[:4] if c is not None]
            self.add("bank", p, ratio=len(give), give=bag(give), get=bag(value[4:]))
        elif kind in (ActionType.CONFIRM_TRADE, ActionType.REJECT_TRADE, ActionType.CANCEL_TRADE):
            self.trade(state, p, kind, value)
        elif kind == ActionType.END_TURN:
            self.add("end", p)
            self.turn += 1
            self.cur = (self.cur + 1) % self.n
            self.free = 0

    def trade(self, state, p, kind, value):
        if kind == ActionType.CANCEL_TRADE:
            return  # 断られた分は REJECT_TRADE で記録済み
        cards = [
            {res(r): k for r, k in zip(RESOURCES, part) if k} for part in (value[:5], value[5:10])
        ]
        if kind == ActionType.CONFIRM_TRADE:
            who = state.color_to_index[value[10]]
            self.add("trade", p, to=who, give=cards[0], get=cards[1], result="accepted", **{"with": who})
        else:
            self.add("trade", self.cur, to=p, give=cards[0], get=cards[1], result="rejected")

    def fix_shortage(self, game, number):
        """銀行の資源が足りず配られなかったときは、実際の手札を「手札を修正」で残す。
        記録アプリは銀行の残りを数えないため"""
        state = game.state
        if self.done != len(state.action_records):
            return
        board = state.board
        want = {}
        for coord, tile in board.map.land_tiles.items():
            if tile.number != number or tile.resource is None or coord == board.robber_coordinate:
                continue
            for node in tile.nodes.values():
                if node in board.buildings:
                    color, building = board.buildings[node]
                    k = 2 if building == "CITY" else 1
                    owed = want.setdefault(tile.resource, {})
                    owed[color] = owed.get(color, 0) + k
        short = [r for r, owed in want.items() if sum(owed.values()) > self.bank[RESOURCES.index(r)]]
        hit = {state.color_to_index[c] for r in short for c in want[r]}
        for i in sorted(hit):
            hand = {res(r): state.player_state[f"P{i}_{r}_IN_HAND"] for r in RESOURCES}
            self.add("adjust", i, set=hand)

    def finish(self, game, winner):
        state = game.state
        self.flush_discards()
        w = state.color_to_index[winner]
        if self.knight:
            # 騎士を使った時点で勝ち（最大騎士力）。盗賊は動かさずに終わるので、同じタイルのまま残す
            tile = self.geo.tile_id[state.board.robber_coordinate]
            self.add("robber", w, tile=tile, via="knight", victim=-1)
            self.add("note", w, text="騎士を使って最大騎士力を取り、勝ち（盗賊は動かしていない）")
        for _ in range(state.player_state[f"P{w}_VICTORY_POINT_IN_HAND"]):
            self.add("vpcard", w)  # 勝った人は勝利点カードを公開する
        points = " / ".join(
            f"{p['name']} {state.player_state[f'P{i}_ACTUAL_VICTORY_POINTS']}点"
            for i, p in enumerate(self.data["players"])
        )
        self.add("end_game", w, text=f"最終得点（未公開の勝利点カードを含む）: {points}")

    def save(self):
        self.data["updatedAt"] = now()
        is_junction = getattr(os.path, "isjunction", lambda _: False)
        if LOG_DIR.exists() and (LOG_DIR.is_symlink() or is_junction(LOG_DIR) or not LOG_DIR.is_dir()):
            raise OSError("LOG_DIR is not a regular directory")
        LOG_DIR.mkdir(exist_ok=True)
        root = LOG_DIR.resolve()
        target = self.path.resolve(strict=False)
        if not target.is_relative_to(root):
            raise OSError("log path escapes LOG_DIR")
        if self.path.exists() and (self.path.is_symlink() or is_junction(self.path)):
            raise OSError("log path is a symlink or junction")
        text = json.dumps({**self.data, "geometry": self.geo.to_json()}, ensure_ascii=False, indent=1)
        fd, tmp_name = tempfile.mkstemp(dir=root, prefix=".catan_log_", suffix=".tmp")
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise


def bot_names(players):
    """「NegiBot2（青）」のような名前を付ける"""
    return {
        p.color: f"{type(p).__name__.removesuffix('Player')}（{COLORS[p.color.value][0]}）"
        for p in players
    }


class CatanLog(SimulationAccumulator):
    """catanatron-play --accumulator catan_log で、全部の対局を logs フォルダに保存する"""

    log = None

    def before(self, game):
        self.log = None
        if GameLog.supports(game):
            self.log = GameLog(game, bot_names(game.state.players), "AI同士の対戦")

    def step(self, game_before_action, action):
        if self.log:
            self.log.update(game_before_action)

    def after(self, game):
        if self.log:
            self.log.update(game)
            self.log.save()
