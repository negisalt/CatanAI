"""NegiBot2: 「1ターン分の手順の先読み」+「自己対戦で学習した評価関数」で指すボット

しくみ
  1. View    … 盤面を軽いデータに写したもの。先読みはこの上で行う（本体のgame.copy()より速い）
  2. 特徴量  … 各プレイヤーの状況（生産力、手札、道の先の土地など）を数字の列にする
  3. Net     … 特徴量から「強さ」を出す小さなニューラルネット。4人の強さを比べて勝率にする
  4. 先読み  … 自分のターンでできる手順（交換→建設→…）を試し、終えたときの勝率が最大のものを選ぶ

相手の手札の中身、伏せた発展カード、山札の順番は見ない（公開情報から推定した値だけを使う）。

重みは同じフォルダの negibot2_weights.json から読む。
"""

import json
import math
import os
import random
import sys

# catanatron-play や play_negibot.py から使うときは Catanatron の、対局の画面（play_catan.py）では自作の catan_engine の型を使う
if "catanatron" in sys.modules:
    from catanatron import ActionType, Player
    from catanatron.models.board import STATIC_GRAPH
    from catanatron.models.enums import CITY, RESOURCES, ROAD, SETTLEMENT, Action, ActionPrompt
    from catanatron.models.map import number_probability
else:
    from catan_engine import (
        CITY,
        RESOURCES,
        ROAD,
        SETTLEMENT,
        STATIC_GRAPH,
        Action,
        ActionPrompt,
        ActionType,
        Player,
        number_probability,
    )

R_INDEX = {r: i for i, r in enumerate(RESOURCES)}  # 木0 土1 羊2 麦3 鉄4
COST = {
    "road": (1, 1, 0, 0, 0),
    "settlement": (1, 1, 1, 1, 0),
    "city": (0, 0, 0, 2, 3),
    "dev": (0, 0, 1, 1, 1),
}
DEV_NAMES = ("KNIGHT", "YEAR_OF_PLENTY", "MONOPOLY", "ROAD_BUILDING", "VICTORY_POINT")
DEV_TOTAL = (14, 2, 2, 2, 5)
NEIGHBORS = {n: tuple(STATIC_GRAPH.neighbors(n)) for n in STATIC_GRAPH.nodes}
EMPTY = (0, 0, 0, 0, 0)


try:
    sumprod = math.sumprod  # Python 3.12以上
except AttributeError:

    def sumprod(a, b):
        return sum(x * y for x, y in zip(a, b))


def edge_of(a, b):
    return (a, b) if a < b else (b, a)


# ============================================================ 盤面（変わらない部分）
class MapInfo:
    def __init__(self, catan_map):
        self.land = catan_map.land_nodes
        self.neighbors = {
            n: tuple(m for m in NEIGHBORS[n] if m in self.land) for n in self.land
        }
        self.node_tiles = {}  # 頂点 -> [(資源, 確率, タイル座標)]
        self.tile_nodes = {}
        for coord, tile in catan_map.land_tiles.items():
            self.tile_nodes[coord] = tuple(tile.nodes.values())
            if tile.resource is None:
                continue
            for n in tile.nodes.values():
                self.node_tiles.setdefault(n, []).append(
                    (R_INDEX[tile.resource], number_probability(tile.number), coord)
                )
        self.port = {}  # 頂点 -> 0..4（2:1の資源） / 5（3:1）
        for res, nodes in catan_map.port_nodes.items():
            for n in nodes:
                self.port[n] = 5 if res is None else R_INDEX[res]
        self.node_prob = {
            n: sum(p for _, p, _ in self.node_tiles.get(n, ())) for n in self.land
        }


# ============================================================ 先読み用の軽い盤面
class View:
    """プレイヤーは席順の番号 0..n-1 で表す"""

    __slots__ = (
        "m", "n", "building", "road", "robber", "settlements", "cities", "roads",
        "hand", "total", "vp", "hidden_vp", "devs", "dev_count", "mystery", "knights",
        "road_len", "road_holder", "army_holder", "bank", "deck", "extra", "played_dev",
        "free_roads", "dev_left", "robbed", "tempo", "cache", "me",
    )  # fmt: skip

    @staticmethod
    def from_game(game, m, me):
        s = game.state
        v = View()
        v.m, v.me = m, me
        v.n = n = len(s.colors)
        ps = s.player_state
        index = s.color_to_index
        v.building = {
            node: (index[c], 2 if kind == CITY else 1)
            for node, (c, kind) in s.board.buildings.items()
        }
        v.road, v.settlements, v.cities, v.roads = {}, [], [], []
        for i, c in enumerate(s.colors):
            b = s.buildings_by_color[c]
            v.settlements.append(tuple(b[SETTLEMENT]) if SETTLEMENT in b else ())
            v.cities.append(tuple(b[CITY]) if CITY in b else ())
            rs = tuple(edge_of(*e) for e in b[ROAD]) if ROAD in b else ()
            v.roads.append(rs)
            for e in rs:
                v.road[e] = i
        v.robber = s.board.robber_coordinate
        hands = [tuple(ps[f"P{i}_{r}_IN_HAND"] for r in RESOURCES) for i in range(n)]
        v.hand = hands[me]
        v.total = [sum(h) for h in hands]  # 相手は枚数だけ使う
        v.vp = [ps[f"P{i}_VICTORY_POINTS"] for i in range(n)]
        v.devs = tuple(ps[f"P{me}_{d}_IN_HAND"] for d in DEV_NAMES)
        v.hidden_vp = v.devs[4]
        v.dev_count = [sum(ps[f"P{i}_{d}_IN_HAND"] for d in DEV_NAMES) for i in range(n)]
        v.mystery = 0  # このターンに買った（まだ中身を知らない想定の）カード
        v.knights = [ps[f"P{i}_PLAYED_KNIGHT"] for i in range(n)]
        v.road_len = [ps[f"P{i}_LONGEST_ROAD_LENGTH"] for i in range(n)]
        v.road_holder = next((i for i in range(n) if ps[f"P{i}_HAS_ROAD"]), None)
        v.army_holder = next((i for i in range(n) if ps[f"P{i}_HAS_ARMY"]), None)
        v.bank = tuple(s.resource_freqdeck)
        v.deck = len(s.development_listdeck)
        v.extra = 0  # 盗賊で奪った（中身を知らない想定の）カード
        v.played_dev = ps[f"P{me}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"]
        v.free_roads = s.free_roads_available if s.is_road_building else 0
        # この番にまだ使える発展カードの枚数（DEV_NAMES の順）。全部合わせて1枚までの決まり（公式ルール）では None
        limit = getattr(game, "dev_limit", "all")
        v.dev_left = None
        if limit != "all":
            mine = s.current_turn_index == me
            left = [k - s._bought_this_turn[d] if mine else 0 for k, d in zip(v.devs[:4], DEV_NAMES)]
            if limit == "knight":
                left[0] = 0 if v.played_dev else min(1, left[0])
            v.dev_left = tuple(left)
        v.robbed = ()  # 先読みの中で、もう独占した資源
        v.tempo = [0] * n
        v.cache = {}
        return v

    def copy(self):
        v = View()
        for name in View.__slots__:
            setattr(v, name, getattr(self, name))
        return v  # リストや辞書は、変更する側が作り直す

    # ---- 変更
    def add_road(self, p, e):
        self.road = dict(self.road)
        self.road[e] = p
        self.roads = list(self.roads)
        self.roads[p] = self.roads[p] + (e,)
        length = longest_road(self, p)
        self.road_len = list(self.road_len)
        self.road_len[p] = length
        h = self.road_holder
        if length >= 5 and h != p and (h is None or length > self.road_len[h]):
            self.set_road_holder(p)
        self.cache = {}

    def set_road_holder(self, p):
        self.vp = list(self.vp)
        if self.road_holder is not None:
            self.vp[self.road_holder] -= 2
        if p is not None:
            self.vp[p] += 2
        self.road_holder = p

    def add_settlement(self, p, node):
        self.building = dict(self.building)
        self.building[node] = (p, 1)
        self.settlements = list(self.settlements)
        self.settlements[p] = self.settlements[p] + (node,)
        self.vp = list(self.vp)
        self.vp[p] += 1
        self.cache = {}
        touching = [self.road.get(edge_of(node, x)) for x in self.m.neighbors[node]]
        for q in set(touching):
            if q is None or q == p or touching.count(q) < 2:
                continue
            self.road_len = list(self.road_len)  # 相手の道を分断した
            self.road_len[q] = longest_road(self, q)
            if self.road_holder == q:
                best = max(self.road_len)
                if self.road_len[q] < best or best < 5:
                    tops = [i for i in range(self.n) if self.road_len[i] == best]
                    self.set_road_holder(tops[0] if best >= 5 and len(tops) == 1 else None)

    def add_city(self, p, node):
        self.building = dict(self.building)
        self.building[node] = (p, 2)
        self.settlements = list(self.settlements)
        self.settlements[p] = tuple(x for x in self.settlements[p] if x != node)
        self.cities = list(self.cities)
        self.cities[p] = self.cities[p] + (node,)
        self.vp = list(self.vp)
        self.vp[p] += 1
        self.cache = dict(self.cache)
        self.cache.pop(p, None)
        self.cache.pop(("pub", p), None)

    def pay(self, cost):
        self.hand = tuple(a - b for a, b in zip(self.hand, cost))
        self.bank = tuple(a + b for a, b in zip(self.bank, cost))
        self.total = list(self.total)
        self.total[self.me] = sum(self.hand)

    def gain(self, cards):
        self.pay(tuple(-c for c in cards))

    def can_dev(self, i):
        if self.dev_left is None:
            return self.devs[i] > 0 and not self.played_dev
        return self.dev_left[i] > 0

    def spend_dev(self, i):
        if self.dev_left is None:
            self.played_dev = True
        else:
            self.dev_left = tuple(k - (j == i) for j, k in enumerate(self.dev_left))

    def play_knight(self):
        p = self.me
        self.devs = (self.devs[0] - 1,) + self.devs[1:]
        self.dev_count = list(self.dev_count)
        self.dev_count[p] -= 1
        self.knights = list(self.knights)
        self.knights[p] += 1
        self.spend_dev(0)
        h = self.army_holder
        if self.knights[p] >= 3 and h != p and (
            h is None or self.knights[p] > self.knights[h]
        ):
            self.vp = list(self.vp)
            if h is not None:
                self.vp[h] -= 2
            self.vp[p] += 2
            self.army_holder = p
        self.cache = {}

    def move_robber(self, coord, victim):
        old = self.robber
        self.robber = coord
        if victim is not None:
            self.total = list(self.total)
            self.total[victim] -= 1
            self.extra += 1
        changed = {
            self.building[n][0]
            for c in (old, coord)
            for n in self.m.tile_nodes[c]
            if n in self.building
        }
        if victim is not None:
            changed.add(victim)
        self.cache = {
            k: x
            for k, x in self.cache.items()
            if (k[1] if isinstance(k, tuple) else k) not in changed
        }

    # ---- 調べもの
    def can_settle(self, node):
        if node in self.building:
            return False
        for x in self.m.neighbors[node]:
            if x in self.building:
                return False
        return True

    def network(self, p):
        """自分の道・家とつながっている頂点（相手の家の上は除く）"""
        nodes = set(self.settlements[p])
        nodes.update(self.cities[p])
        for e in self.roads[p]:
            nodes.update(e)
        b = self.building
        return {x for x in nodes if x not in b or b[x][0] == p}

    def open_edges(self, p):
        out = set()
        for a in self.network(p):
            for x in self.m.neighbors[a]:
                e = edge_of(a, x)
                if e not in self.road:
                    out.add(e)
        return out

    def rates(self, p):
        rates = [4] * 5
        ports = {
            self.m.port[x]
            for x in self.settlements[p] + self.cities[p]
            if x in self.m.port
        }
        if 5 in ports:
            rates = [3] * 5
        for r in ports:
            if r < 5:
                rates[r] = 2
        return rates


def longest_road(v, p):
    adj = {}
    for a, b in v.roads[p]:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    building = v.building
    blocked = {x for x in adj if x in building and building[x][0] != p}
    best = 0
    used = set()

    def walk(node, length):
        nonlocal best
        if length > best:
            best = length
        if length and node in blocked:
            return
        for x in adj[node]:
            e = edge_of(node, x)
            if e not in used:
                used.add(e)
                walk(x, length + 1)
                used.discard(e)

    for start in adj:
        walk(start, 0)
    return best


# ============================================================ 特徴量
PUBLIC_SIZE = 37
SELF_SIZE = PUBLIC_SIZE + 26


def public_features(v, p):
    """誰から見ても分かる情報"""
    m = v.m
    prod = [0.0] * 5
    blocked = 0.0
    robber = v.robber
    port2 = [0] * 5
    port3 = 0
    for nodes, k in ((v.settlements[p], 1), (v.cities[p], 2)):
        for n in nodes:
            for r, pr, coord in m.node_tiles.get(n, ()):
                prod[r] += pr * k
                if coord == robber:
                    blocked += pr * k
            port = m.port.get(n)
            if port is not None:
                if port == 5:
                    port3 = 1
                else:
                    port2[port] = 1

    # 道の先の土地：0〜3本の道で届く、いちばん良い場所
    best = [0.0] * 4
    second = 0.0
    count0 = 0
    building, road = v.building, v.road
    neighbors = m.neighbors
    seen = v.network(p)
    frontier = list(seen)
    values = []
    for d in range(4):
        for n in frontier:
            if v.can_settle(n):
                val = 0.0
                for r, pr, _ in m.node_tiles.get(n, ()):
                    val += pr * (1.0 if prod[r] > 0 else 1.4)
                port = m.port.get(n)
                if port is not None:
                    val += 0.03 if port == 5 else 0.02 + 0.3 * prod[port]
                values.append(val)
                if d == 0:
                    count0 += 1
                if val > best[d]:
                    best[d] = val
        if d == 3:
            break
        nxt = []
        for a in frontier:
            if d and a in building:
                continue
            for x in neighbors[a]:
                if x not in seen and edge_of(a, x) not in road:
                    if x in building and building[x][0] != p:
                        continue
                    seen.add(x)
                    nxt.append(x)
        frontier = nxt
        best[d + 1] = best[d]
        if d == 1 and len(values) > 1:
            values.sort()
            second = values[-2]

    total = v.total[p]
    vp = v.vp[p]
    ns, nc = len(v.settlements[p]), len(v.cities[p])
    s = sum(prod)
    others_k = max(v.knights[q] for q in range(v.n) if q != p)
    others_r = max(v.road_len[q] for q in range(v.n) if q != p)
    tempo = v.tempo[p]
    return [
        vp / 10, max(0, vp - 5) / 5, max(0, vp - 7) / 3,
        prod[0] * 4, prod[1] * 4, prod[2] * 4, prod[3] * 4, prod[4] * 4,
        s * 2, blocked * 4, sum(1 for x in prod if x > 0) / 5,
        min(prod[3] / 2, prod[4] / 3) * 10, min(prod[:4]) * 10,
        port3, sum(a * b for a, b in zip(prod, port2)) * 4,
        total / 10, max(0, total - 7) / 5,
        v.dev_count[p] / 5, v.knights[p] / 5, float(v.army_holder == p),
        (v.knights[p] - others_k) / 4,
        v.road_len[p] / 10, float(v.road_holder == p), (v.road_len[p] - others_r) / 6,
        ns / 5, nc / 4, float(ns == 5),
        best[0] * 3, best[1] * 3, best[2] * 3, best[3] * 3, second * 3, min(count0, 3) / 3,
        float(tempo == 0), float(tempo == 1), float(tempo == 2), len(v.roads[p]) / 15,
    ]  # fmt: skip


def self_features(v):
    """自分だけが知っている情報を足したもの"""
    p = v.me
    f = v.cache.get(("pub", p))
    if f is None:
        f = public_features(v, p)
        v.cache[("pub", p)] = f
    h = v.hand
    d = v.devs
    t = sum(h) + v.extra
    f = f[:]
    f[15] = t / 10
    f[16] = max(0, t - 7) / 5
    f[17] = (v.dev_count[p] + v.mystery) / 5
    my = v.mystery
    vp = v.vp[p] + v.hidden_vp + 0.2 * my
    dc = max(0, 2 - h[3]) + max(0, 3 - h[4])
    ds = sum(1 for x in h[:4] if x == 0)
    dd = sum(1 for x in h[2:] if x == 0)
    rates = v.rates(p)
    spare_c = sum(
        max(0, x - c) // k for x, c, k in zip(h, COST["city"], rates)
    )
    spare_s = sum(
        max(0, x - c) // k for x, c, k in zip(h, COST["settlement"], rates)
    )
    has_s = bool(v.settlements[p])
    spot = f[27] > 0
    others_k = max(v.knights[q] for q in range(v.n) if q != p)
    f += [
        vp / 10, max(0, vp - 7) / 3, float(vp >= 9),
        min(h[0], 4) / 4, min(h[1], 4) / 4, min(h[2], 4) / 4, min(h[3], 4) / 4, min(h[4], 4) / 4,
        dc / 5, max(0, dc - spare_c) / 5, float(dc <= spare_c and has_s),
        ds / 4, max(0, ds - spare_s) / 4, float(ds <= spare_s and spot),
        dd / 3, float(h[0] > 0 and h[1] > 0),
        (d[0] + 0.56 * my) / 3, (d[1] + 0.08 * my), (d[2] + 0.08 * my), (d[3] + 0.08 * my),
        (v.knights[p] + d[0] + 0.56 * my - others_k) / 4,
        v.hidden_vp / 3, float(d[0] > 0 and f[9] > 0),
        max(0, 1 - max(dc - spare_c, 0)) * f[27],
        float(vp >= 8 and (dc <= spare_c or (ds <= spare_s and spot))),
        float(vp >= 9 and d[0] + 0.0 > 0),
    ]  # fmt: skip
    return f


# ============================================================ 評価関数（小さなニューラルネット）
class Net:
    """入力 -> 隠れ層1 -> 隠れ層2 -> 強さ（活性化はReLU）。標準ライブラリだけで計算する"""

    def __init__(self, layers):
        # layers: [(重み行列, バイアス), ...]
        self.layers = [([tuple(row) for row in w], tuple(b)) for w, b in layers]

    def __call__(self, x):
        last = len(self.layers) - 1
        for i, (w, b) in enumerate(self.layers):
            y = [sumprod(row, x) + c for row, c in zip(w, b)]
            if i == last:
                return y[0]
            x = [a if a > 0 else 0.0 for a in y]


class Evaluator:
    def __init__(self, path):
        with open(path) as f:
            data = json.load(f)
        self.self_net = Net(data["self"])
        self.public_net = Net(data["public"])

    def __call__(self, v):
        """自分の勝率の見込み（0〜1）。10点に届いていれば1より大きい値"""
        me = v.me
        if v.vp[me] + v.hidden_vp >= 10:
            return 2.0
        bonus = 0.0
        if v.mystery and v.vp[me] + v.hidden_vp == 9:
            bonus = 0.2  # 買ったカードが勝利点ならその場で勝ち
        cache = v.cache
        scores = [0.0] * v.n
        top = -1e9
        for q in range(v.n):
            if q == me:
                s = self.self_net(self_features(v))
            else:
                s = cache.get(q)
                if s is None:
                    s = cache[q] = self.public_net(public_features(v, q))
            scores[q] = s
            if s > top:
                top = s
        exps = [math.exp(s - top) for s in scores]
        value = exps[me] / sum(exps)
        return bonus + (1 - bonus) * value


# ============================================================ 相手の手札の推定
class HandTracker:
    """公開情報だけで相手の手札を推定する。盗賊で動いたカードだけは種類が見えないので割合で分ける"""

    def __init__(self, game, me):
        self.me = me
        self.est = [[0.0] * 5 for _ in game.state.colors]
        self.last = self.snapshot(game)
        self.pending = None

    @staticmethod
    def snapshot(game):
        ps = game.state.player_state
        return [
            [ps[f"P{i}_{r}_IN_HAND"] for r in RESOURCES]
            for i in range(len(game.state.colors))
        ]

    def update(self, game, next_action):
        """直前の行動の結果を反映する"""
        now = self.snapshot(game)
        a = self.pending
        stolen_from = None
        if a is not None and a.action_type == ActionType.MOVE_ROBBER and a.value[1]:
            index = game.state.color_to_index
            stolen_from, thief = index[a.value[1]], index[a.color]
        if stolen_from is not None and self.me not in (stolen_from, thief):
            e = self.est[stolen_from]
            t = sum(e)
            if t > 0:
                for r in range(5):
                    x = e[r] / t
                    e[r] -= x
                    self.est[thief][r] += x
        else:
            for i, (x, y) in enumerate(zip(self.last, now)):
                if x != y:
                    e = self.est[i]
                    for r in range(5):
                        e[r] = max(0.0, e[r] + y[r] - x[r])
                    t, s = sum(y), sum(e)
                    if s > 0:
                        self.est[i] = [z * t / s for z in e]
        self.last = now
        self.pending = next_action


# ============================================================ 先読み
def trade_options(hand, bank, rates, cost):
    """costを払えるようにする交換の組み合わせ [(出す, もらう), ...] を列挙する"""
    need = [r for r in range(5) for _ in range(max(0, cost[r] - hand[r]))]
    if not need:
        return [()]
    if len(need) > 3 or any(bank[r] < need.count(r) for r in need):
        return []
    spare = [max(0, hand[r] - cost[r]) // rates[r] for r in range(5)]
    if sum(spare) < len(need):
        return []
    out = []

    def rec(i, start, acc):
        if i == len(need):
            out.append(tuple(acc))
            return
        for r in range(start, 5):
            if spare[r] and r not in need:
                spare[r] -= 1
                rec(i + 1, r, acc + [(r, need[i])])
                spare[r] += 1

    rec(0, 0, [])
    return out


class Planner:
    BEAM = 20
    DEPTH = 8

    def __init__(self, evaluate, color, est):
        self.evaluate = evaluate
        self.color = color
        self.est = est

    def act(self, kind, value=None):
        return Action(self.color, kind, value)

    def trade_action(self, give, get, rate):
        g = [RESOURCES[give]] * rate + [None] * (4 - rate)
        return self.act(ActionType.MARITIME_TRADE, tuple(g + [RESOURCES[get]]))

    def do_trades(self, v, trades, rates):
        steps = []
        for give, get in trades:
            cost = [0] * 5
            cost[give] = rates[give]
            cost[get] -= 1
            v.pay(cost)
            steps.append(self.trade_action(give, get, rates[give]))
        return steps

    def robber_moves(self, v, coords=None):
        """(行動, 移動後のView)"""
        out = []
        for coord, nodes in v.m.tile_nodes.items():
            if coord == v.robber:
                continue
            victims = {
                v.building[n][0]
                for n in nodes
                if n in v.building and v.building[n][0] != v.me
            }
            victims = {q for q in victims if v.total[q] >= 1} or {None}
            for q in victims:
                w = v.copy()
                w.move_robber(coord, q)
                out.append(((coord, q), w))
        return out

    def expand(self, v, playable, after_roll):
        """1手（交換+建設などのひとまとまり）進めた局面を列挙する"""
        me, out = v.me, []
        if v.free_roads:
            for e in v.open_edges(me):
                w = v.copy()
                w.add_road(me, e)
                w.free_roads -= 1
                if len(w.roads[me]) >= 15:
                    w.free_roads = 0
                out.append(([self.act(ActionType.BUILD_ROAD, e)], w))
            return out

        if "KNIGHT" in playable and v.can_dev(0):
            w0 = v.copy()
            w0.play_knight()
            best = max(
                (w for _, w in self.robber_moves(w0)), key=self.evaluate, default=None
            )
            if best is not None:
                out.append(([self.act(ActionType.PLAY_KNIGHT_CARD)], best))
        if not after_roll:
            return out
        if v.dev_left is not None or not v.played_dev:
            if "ROAD_BUILDING" in playable and v.can_dev(3) and len(v.roads[me]) < 15:
                if v.open_edges(me):
                    w = self.use_dev(v, 3)
                    w.free_roads = min(2, 15 - len(v.roads[me]))
                    out.append(([self.act(ActionType.PLAY_ROAD_BUILDING)], w))
            if "YEAR_OF_PLENTY" in playable and v.can_dev(1):
                for a in range(5):
                    for b in range(a, 5):
                        cards = [0] * 5
                        cards[a] += 1
                        cards[b] += 1
                        if any(c > x for c, x in zip(cards, v.bank)):
                            continue
                        w = self.use_dev(v, 1)
                        w.gain(cards)
                        out.append(
                            (
                                [
                                    self.act(
                                        ActionType.PLAY_YEAR_OF_PLENTY,
                                        (RESOURCES[a], RESOURCES[b]),
                                    )
                                ],
                                w,
                            )
                        )
            if "MONOPOLY" in playable and v.can_dev(2):
                for r in range(5):
                    if r in v.robbed:
                        continue
                    got = [
                        min(int(self.est[q][r] + 0.35), v.total[q]) if q != me else 0
                        for q in range(v.n)
                    ]
                    if not sum(got):
                        continue
                    w = self.use_dev(v, 2)
                    w.robbed = v.robbed + (r,)
                    w.total = [t - g for t, g in zip(w.total, got)]
                    hand = list(w.hand)
                    hand[r] += sum(got)
                    w.hand = tuple(hand)
                    w.total[me] = sum(hand)
                    w.cache = {}
                    out.append(([self.act(ActionType.PLAY_MONOPOLY, RESOURCES[r])], w))

        rates = v.rates(me)
        hand = v.hand
        targets = []
        if v.settlements[me] and len(v.cities[me]) < 4:
            targets.append(("city", v.settlements[me]))
        if len(v.settlements[me]) < 5:
            spots = [n for n in v.network(me) if v.can_settle(n)]
            if spots:
                targets.append(("settlement", spots))
        if len(v.roads[me]) < 15:
            targets.append(("road", None))
        if v.deck - v.mystery > 0:
            targets.append(("dev", (None,)))
        for kind, places in targets:
            cost = COST[kind]
            options = trade_options(hand, v.bank, rates, cost)
            if not options:
                continue
            if places is None:
                places = v.open_edges(me)
            for trades in options:
                base = v.copy()
                steps = self.do_trades(base, trades, rates)
                base.pay(cost)
                for place in places:
                    w = base.copy()
                    if kind == "city":
                        w.add_city(me, place)
                        a = self.act(ActionType.BUILD_CITY, place)
                    elif kind == "settlement":
                        w.add_settlement(me, place)
                        a = self.act(ActionType.BUILD_SETTLEMENT, place)
                    elif kind == "road":
                        w.add_road(me, place)
                        a = self.act(ActionType.BUILD_ROAD, place)
                    else:
                        w.mystery += 1
                        a = self.act(ActionType.BUY_DEVELOPMENT_CARD)
                    out.append((steps + [a], w))
        # 交換だけ（次のターンの準備や、7で捨てないため）
        for r in range(5):
            if hand[r] >= rates[r]:
                for g in range(5):
                    if g != r and v.bank[g] > 0:
                        w = v.copy()
                        out.append((self.do_trades(w, [(r, g)], rates), w))
        return out

    def plan(self, view, playable, after_roll=True):
        """[(勝率, 手順)] を良い順に返す。手順が空なら「何もしない」"""
        start = self.evaluate(view)
        results = [(start, [])] if not view.free_roads else []
        beam = [(start, 0, [], view)]
        seen = set()
        order = 0
        for _ in range(self.DEPTH):
            nxt = []
            for _, _, steps, v in beam:
                for more, w in self.expand(v, playable, after_roll):
                    key = (
                        w.hand, frozenset(w.roads[w.me]), frozenset(w.settlements[w.me]),
                        frozenset(w.cities[w.me]), w.mystery, w.devs, w.free_roads, w.robber,
                    )  # fmt: skip
                    if key in seen:
                        continue
                    seen.add(key)
                    order += 1
                    value = self.evaluate(w)
                    path = steps + more
                    nxt.append((value, order, path, w))
                    if not w.free_roads:
                        results.append((value, path))
            if not nxt:
                break
            nxt.sort(key=lambda t: -t[0])
            if nxt[0][0] >= 2.0:
                break
            beam = nxt[: self.BEAM]
        results.sort(key=lambda t: (-t[0], len(t[1])))
        return results

    def use_dev(self, v, i):
        w = v.copy()
        d = list(w.devs)
        d[i] -= 1
        w.devs = tuple(d)
        w.dev_count = list(w.dev_count)
        w.dev_count[w.me] -= 1
        w.spend_dev(i)
        w.cache = {k: x for k, x in w.cache.items() if k != ("pub", w.me)}
        return w


# ============================================================ 初期配置
def quick_node_score(v, p, node):
    """初期配置の他プレイヤーの動きを予想するための簡単な点数"""
    have = set()
    for n in v.settlements[p]:
        have.update(r for r, _, _ in v.m.node_tiles.get(n, ()))
    score = 0.0
    new = set()
    for r, pr, _ in v.m.node_tiles.get(node, ()):
        score += pr * (1.0, 1.0, 0.9, 1.15, 1.15)[r]
        if r not in have:
            new.add(r)
    return score + 0.03 * len(new) + (0.015 if node in v.m.port else 0)


def quick_place(v, p):
    spots = [n for n in v.m.land if v.can_settle(n)]
    node = max(spots, key=lambda n: quick_node_score(v, p, n))
    v.add_settlement(p, node)
    v.add_road(p, best_first_road(v, node))


def best_first_road(v, node):
    """2本先の空き地がいちばん良い方向"""
    best, best_edge = -1.0, None
    for a in v.m.neighbors[node]:
        if edge_of(node, a) in v.road:
            continue
        val = 0.0
        for b in v.m.neighbors[a]:
            if b != node and v.can_settle(b):
                val = max(val, v.m.node_prob[b])
        if val > best:
            best, best_edge = val, edge_of(node, a)
    return best_edge


def second_house_cards(v, p, node):
    h = [0] * 5
    for r, _, _ in v.m.node_tiles.get(node, ()):
        h[r] += 1
    return tuple(h)


# ============================================================ ボット本体
class NegiBot2(Player):
    """ねぎ塩のボット2号：先読み + 学習した評価関数"""

    LABEL = "NegiBot2"
    WEIGHTS = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "negibot2_weights.json"
    )
    _evaluators = {}

    explore = 0.0  # 学習用：この確率で最善以外の手順を選ぶ

    @property
    def evaluate(self):
        path = self.WEIGHTS
        if path not in NegiBot2._evaluators:
            NegiBot2._evaluators[path] = Evaluator(path)
        return NegiBot2._evaluators[path]

    # ---- 対局を見る
    def before(self, game):
        self.map_info = MapInfo(game.state.board.map)
        self.me = game.state.color_to_index[self.color]
        self.tracker = HandTracker(game, self.me)
        self.queue = []

    def step(self, game, action):
        self.tracker.update(game, action)

    # ---- 行動を選ぶ
    def decide(self, game, playable_actions):
        actions = list(playable_actions)
        if len(actions) == 1:
            self.queue = []
            return actions[0]
        if getattr(self, "tracker", None) is None or self.tracker.last is None:
            self.before(game)
        prompt = game.state.current_prompt
        if prompt == ActionPrompt.PLAY_TURN:
            return self.play_turn(game, actions)
        self.queue = []
        if prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT:
            return self.initial_settlement(game, actions)
        if prompt == ActionPrompt.BUILD_INITIAL_ROAD:
            return self.initial_road(game, actions)
        if prompt == ActionPrompt.MOVE_ROBBER:
            return self.robber(game, actions)
        if prompt == ActionPrompt.DISCARD:
            return self.discard(game, actions)
        if prompt == ActionPrompt.DECIDE_TRADE:
            return self.answer_trade(game, actions)
        return actions[0]

    def view(self, game, next_player=None):
        """next_player: 次にサイコロを振る人（省略時は、自分がターンを終えた後を想定）"""
        v = View.from_game(game, self.map_info, self.me)
        n = v.n
        if next_player is None:
            next_player = (game.state.current_turn_index + 1) % n
        v.tempo = [(i - next_player) % n for i in range(n)]
        return v

    def planner(self):
        return Planner(self.evaluate, self.color, self.tracker.est)

    def pick(self, results):
        if self.explore and random.random() < self.explore and len(results) > 1:
            return random.choice(results[1:6])
        return results[0]

    def play_turn(self, game, actions):
        if self.queue and self.queue[0] in actions:
            return self.queue.pop(0)
        self.queue = []
        kinds = {a.action_type for a in actions}
        playable = {
            name
            for name, t in (
                ("KNIGHT", ActionType.PLAY_KNIGHT_CARD),
                ("YEAR_OF_PLENTY", ActionType.PLAY_YEAR_OF_PLENTY),
                ("MONOPOLY", ActionType.PLAY_MONOPOLY),
                ("ROAD_BUILDING", ActionType.PLAY_ROAD_BUILDING),
            )
            if t in kinds
        }
        v = self.view(game)
        planner = self.planner()
        if ActionType.ROLL in kinds:
            return self.before_roll(v, planner, playable)

        results = planner.plan(v, playable)
        value, steps = self.pick(results)
        if not steps:
            return Action(self.color, ActionType.END_TURN, None)
        # 騎士は先に使う（奪ったカードを見てから続きを考え直せる）
        for a in steps:
            if a.action_type == ActionType.PLAY_KNIGHT_CARD:
                return a
        first, rest = steps[0], steps[1:]
        if first.action_type not in (
            ActionType.BUY_DEVELOPMENT_CARD,
            ActionType.PLAY_MONOPOLY,
        ):
            self.queue = rest
        return self.legal(first, actions)

    def before_roll(self, v, planner, playable):
        """サイコロの前に使うのは騎士だけ。自分の土地が止められているか、使えば勝てるとき"""
        roll = Action(self.color, ActionType.ROLL, None)
        if "KNIGHT" not in playable:
            return roll
        mine = any(
            n in v.building and v.building[n][0] == self.me
            for n in v.m.tile_nodes[v.robber]
        )
        w = v.copy()
        w.play_knight()
        if w.vp[self.me] + w.hidden_vp >= 10:
            return Action(self.color, ActionType.PLAY_KNIGHT_CARD, None)
        if not mine:
            return roll
        results = planner.plan(v, {"KNIGHT"}, after_roll=False)
        return results[0][1][0] if results[0][1] else roll

    @staticmethod
    def legal(action, actions):
        if action in actions:
            return action
        # 道の向きなど、表し方だけが違う場合
        for a in actions:
            if a.action_type == action.action_type and (
                a.value == action.value
                or (
                    isinstance(a.value, tuple)
                    and None not in a.value
                    and sorted(map(str, a.value)) == sorted(map(str, action.value))
                )
            ):
                return a
        for a in actions:
            if a.action_type == ActionType.END_TURN:
                return a
        return actions[0]

    def robber(self, game, actions):
        colors = game.state.color_to_index
        v = self.view(game)
        scored = []
        for a in actions:
            coord, victim = a.value
            w = v.copy()
            w.move_robber(coord, None if victim is None else colors[victim])
            scored.append((self.evaluate(w), a))
        scored.sort(key=lambda t: -t[0])
        return self.pick(scored)[1]

    def discard(self, game, actions):
        v = self.view(game)
        best, best_value = None, -1.0
        for a in actions:
            w = v.copy()
            cost = [0] * 5
            cost[R_INDEX[a.value]] = 1
            w.pay(cost)
            value = self.evaluate(w)
            if value > best_value:
                best, best_value = a, value
        return best

    def answer_trade(self, game, actions):
        reject = next(a for a in actions if a.action_type == ActionType.REJECT_TRADE)
        accept = [a for a in actions if a.action_type == ActionType.ACCEPT_TRADE]
        if not accept:
            return reject
        offer = accept[0].value
        v = self.view(game)
        proposer = game.state.current_turn_index
        if v.vp[proposer] >= 8:
            return reject
        w = v.copy()
        w.pay(tuple(ask - give for give, ask in zip(offer[:5], offer[5:10])))
        w.cache = {}
        w.total[proposer] += sum(offer[5:10]) - sum(offer[:5])
        # 相手も得をするので、自分がはっきり得をするときだけ受ける
        return accept[0] if self.evaluate(w) > self.evaluate(v) * 1.08 else reject

    # ---- 初期配置：残りの人の配置を予想して、全員が置き終えた局面の勝率で比べる
    def finish_draft(self, v, order):
        for p in order:
            quick_place(v, p)
        v.hand = EMPTY
        nodes = v.settlements[self.me]
        if len(nodes) > 1:
            v.hand = second_house_cards(v, self.me, nodes[1])
        v.total = [
            sum(second_house_cards(v, q, v.settlements[q][1])) for q in range(v.n)
        ]
        v.tempo = list(range(v.n))
        v.cache = {}
        return self.evaluate(v)

    def draft_order(self, v):
        """このあと置く人の順番（いま置いている自分の分は除く）"""
        full = list(range(v.n)) + list(range(v.n - 1, -1, -1))
        done = sum(len(s) for s in v.settlements)
        return full[done + 1 :]

    def initial_settlement(self, game, actions):
        v = self.view(game)
        order = self.draft_order(v)
        nodes = [a.value for a in actions]
        nodes.sort(key=lambda n: -quick_node_score(v, self.me, n))
        scored = []
        for node in nodes[:16]:
            best = None
            for a in v.m.neighbors[node]:
                w = v.copy()
                w.add_settlement(self.me, node)
                w.add_road(self.me, edge_of(node, a))
                value = self.finish_draft(w, order)
                if best is None or value > best:
                    best = value
            scored.append((best, node))
        scored.sort(key=lambda t: -t[0])
        node = self.pick(scored)[1]
        return Action(self.color, ActionType.BUILD_SETTLEMENT, node)

    def initial_road(self, game, actions):
        v = self.view(game)
        full = list(range(v.n)) + list(range(v.n - 1, -1, -1))
        order = full[sum(len(s) for s in v.settlements) :]
        scored = []
        for a in actions:
            w = v.copy()
            w.add_road(self.me, edge_of(*a.value))
            scored.append((self.finish_draft(w, order), a))
        scored.sort(key=lambda t: -t[0])
        return self.pick(scored)[1]
