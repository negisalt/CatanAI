"""戦い方を、読める数字で表した方針

できる手ごとに「都市に近づく」「首位から奪う」などの特徴を計算し、重みを掛けて足した点が高い手ほど選びやすくする。
train.py は、この重みを対局の結果から学習する。重みを見れば、どんな戦い方が身についたかがわかる。

使うのは、その席から見える情報だけ（相手の手札は、公開情報からの推定）。
"""

import json
import math
import random
from functools import lru_cache
from pathlib import Path

from rl.catan_env import ACTIONS
from catan_engine import CITY, COSTS, RESOURCES, ROAD, SETTLEMENT, STATIC_GRAPH, compute_longest_road

# (名前, 説明)。順番を変えると、前に学習した重みが使えなくなる（読み込むときに名前を確かめる）
FEATURES = (
    ("settlement", "開拓地を置く"),
    ("settlement_pips", "開拓地: 数字が出やすい場所"),
    ("settlement_new", "開拓地: まだ取れない資源が増える場所"),
    ("settlement_port", "開拓地: 港"),
    ("city", "都市にする"),
    ("city_pips", "都市: 数字が出やすい場所"),
    ("road", "道を作る"),
    ("road_spot", "道: 開拓地を置ける場所に届く（出やすい場所ほど大）"),
    ("road_toward", "道: あと1本で、置ける場所に届く（出やすい場所ほど大）"),
    ("road_longer", "道: 自分の一番長い道が伸びる"),
    ("road_bonus", "道: 最長交易路を取る"),
    ("buy_dev", "発展カードを買う"),
    ("knight", "騎士を使う"),
    ("knight_free", "騎士: 自分の土地から盗賊をどかす"),
    ("knight_bonus", "騎士: 最大騎士力を取る"),
    ("road_building", "街道建設を使う"),
    ("year_of_plenty", "発見を使う"),
    ("monopoly", "独占を使う"),
    ("bank", "銀行・港と交換する"),
    ("offer", "交渉を持ちかける"),
    ("offer_likely", "交渉: 相手が持っていそうなカードを頼む"),
    ("counter", "逆提案をする"),
    ("accept", "提案を受ける"),
    ("confirm", "交渉を成立させる"),
    ("deal_leader", "交渉: 得点の高い相手と交換する"),
    ("end", "ターンを終える"),
    ("end_over", "手札が7枚を超えたまま終える（1枚ごと）"),
    ("near_road", "手札: 道の材料がそろう"),
    ("near_settlement", "手札: 開拓地の材料がそろう"),
    ("near_city", "手札: 都市の材料がそろう"),
    ("near_dev", "手札: 発展カードの材料がそろう"),
    ("cards", "手札: 枚数が増える"),
    ("rob_block", "盗賊: 相手の出やすい土地を止める"),
    ("rob_self", "盗賊: 自分の土地を止める"),
    ("rob_leader", "盗賊: 得点の高い相手から奪う"),
    ("rob_cards", "盗賊: 手札の多い相手から奪う"),
)
NAMES = tuple(n for n, _ in FEATURES)
N = len(FEATURES)
F = {n: i for i, n in enumerate(NAMES)}
_NEAR = F["near_road"]
_COST = (COSTS[ROAD], COSTS[SETTLEMENT], COSTS[CITY], COSTS["DEV"])
_PAY = {"road": COSTS[ROAD], "settlement": COSTS[SETTLEMENT], "city": COSTS[CITY], "buy_dev": COSTS["DEV"]}
_R = {r: i for i, r in enumerate(RESOURCES)}


@lru_cache(200_000)
def _missing(hand):
    """道・開拓地・都市・発展カードに、あと何枚足りないか"""
    return tuple(sum(c - h for h, c in zip(hand, cost) if c > h) for cost in _COST)


@lru_cache(200_000)
def _swap(hand, lose, gain):
    """手札が変わったときの near_* と cards。0 のものは省く"""
    after = tuple(max(0, h - a + b) for h, a, b in zip(hand, lose, gain))
    out = [(_NEAR + i, float(a - b)) for i, (a, b) in enumerate(zip(_missing(hand), _missing(after))) if a != b]
    more = sum(after) - sum(hand)
    if more:
        out.append((F["cards"], more / 2))
    return out


_ZERO = (0,) * 5
_ONE = tuple(tuple(int(i == k) for i in range(5)) for k in range(5))


class _BoardInfo:
    def __init__(self, board):
        self.pips = {n: sum(p.values()) * 36 for n, p in board.node_production.items()}
        self.kinds = {n: frozenset(p) for n, p in board.node_production.items()}
        self.ports = frozenset(n for nodes in board.port_nodes.values() for n in nodes)
        self.tiles = [
            (c, tuple(t.nodes.values()), 6 - abs(7 - t.number) if t.number else 0) for c, t in board.land_tiles.items()
        ]


def board_info(board):
    if not hasattr(board, "_policy_info"):
        board._policy_info = _BoardInfo(board)
    return board._policy_info


def candidates(env):
    """選ぶ手の候補と、それぞれの特徴 [(番号, 値), ...]。役に立ちようのない交渉は、先に外す"""
    me, game, s = env.actor, env.game, env.state
    ps, board, info = s.player_state, s.board, board_info(s.board.map)
    hand, color, phase = env.table.hand(me), s.colors[me], env.phase
    setup = phase in ("settlement", "first_road")
    mine = s.buildings_by_color[color]
    ids, feats, kinds = [], [], []
    network = length = None

    def vp(q):
        return ps[f"P{q}_VICTORY_POINTS"] / 10

    for a in env.legal_actions():
        name, value = ACTIONS[a]
        f = []
        if name == "offer":
            give, get = value
            deal = _swap(hand, give, get)
            if not any(i < _NEAR + 4 and x > 0 for i, x in deal):
                continue
            if phase == "reply":
                name = "counter"
                f = [(F["counter"], 1.0), (F["deal_leader"], vp(env.turn))]
                asked = [env.turn]
            else:
                f = [(F["offer"], 1.0)]
                asked = [q for q in range(env.n) if q != me]
            likely = max(min(1.0, *(e - g + 1 for e, g in zip(env.tracker.est[q], get) if g)) for q in asked)
            f.append((F["offer_likely"], max(0.0, likely)))
            f += deal
        elif name in _PAY:
            f = [(F[name], 1.0)]
            if name == "road":
                if network is None:
                    network = {value[0], value[1]} & set(mine[SETTLEMENT]) if setup else game._network_nodes(me)
                    length = ps[f"P{me}_LONGEST_ROAD_LENGTH"]
                spot = toward = 0.0
                for x in value:
                    if x in network:
                        continue
                    if game._can_settle_node(x):
                        spot = max(spot, info.pips[x])
                    elif x in board.buildings:
                        continue
                    for y in STATIC_GRAPH.neighbors(x):
                        if y not in network and y not in value and game._can_settle_node(y):
                            toward = max(toward, info.pips[y])
                if spot:
                    f.append((F["road_spot"], spot / 10))
                if toward:
                    f.append((F["road_toward"], toward / 10))
                if not setup:
                    new = compute_longest_road(mine[ROAD] + [value], board.buildings, color)
                    if new > length:
                        f.append((F["road_longer"], 1.0))
                        if new >= 5 and new > board.road_length and board.road_color != color:
                            f.append((F["road_bonus"], 1.0))
            elif name == "settlement":
                f.append((F["settlement_pips"], info.pips[value] / 10))
                have = set().union(*(info.kinds[x] for x in mine[SETTLEMENT] + mine[CITY]))
                f.append((F["settlement_new"], float(len(info.kinds[value] - have))))
                if value in info.ports:
                    f.append((F["settlement_port"], 1.0))
            elif name == "city":
                f.append((F["city_pips"], info.pips[value] / 10))
            if not setup and phase != "free_road":
                f += _swap(hand, _PAY[name], _ZERO)
        elif name == "end":
            f = [(F["end"], 1.0)]
            if sum(hand) > 7:
                f.append((F["end_over"], float(sum(hand) - 7)))
        elif name == "bank":
            give, get = _R[value[0]], _R[value[1]]
            rate = _rate(env.game, me)[give]
            f = [(F["bank"], 1.0)] + _swap(hand, tuple(rate * x for x in _ONE[give]), _ONE[get])
        elif name == "robber":
            tile, k = value
            _, nodes, pips = info.tiles[tile]
            for x in nodes:
                b = board.buildings.get(x)
                if b:
                    power = pips * (2 if b[1] == CITY else 1) / 10
                    f.append((F["rob_self" if b[0] == color else "rob_block"], power))
            if k:
                q = (me + k) % env.n
                f += [(F["rob_leader"], vp(q)), (F["rob_cards"], sum(env.table.hand(q)) / 10)]
        elif name == "knight":
            f = [(F["knight"], 1.0)]
            nodes = board.map.land_tiles[board.robber_coordinate].nodes.values()
            if any(x in board.buildings and board.buildings[x][0] == color for x in nodes):
                f.append((F["knight_free"], 1.0))
            played = ps[f"P{me}_PLAYED_KNIGHT"] + 1
            others = max(ps[f"P{q}_PLAYED_KNIGHT"] for q in range(env.n) if q != me)
            if played >= 3 and played > others and not ps[f"P{me}_HAS_ARMY"]:
                f.append((F["knight_bonus"], 1.0))
        elif name == "year_of_plenty":
            gain = tuple(value.count(r) for r in RESOURCES)
            f = [(F[name], 1.0)] + _swap(hand, _ZERO, gain)
        elif name == "monopoly":
            r = _R[value]
            got = round(sum(env.tracker.est[q][r] for q in range(env.n) if q != me))
            f = [(F[name], 1.0)] + _swap(hand, _ZERO, tuple(got * x for x in _ONE[r]))
        elif name == "discard":
            f = list(_swap(hand, _ONE[_R[value]], _ZERO))
        elif name == "accept":
            f = [(F[name], 1.0), (F["deal_leader"], vp(env.turn))] + _swap(hand, env.offer.get, env.offer.give)
        elif name == "confirm":
            q = (me + value) % env.n
            o = env.counters.get(q)
            give, get = (env.offer.give, env.offer.get) if o is None else (o.get, o.give)
            f = [(F[name], 1.0), (F["deal_leader"], vp(q))] + _swap(hand, give, get)
        elif name == "road_building":
            f = [(F[name], 1.0)]
        ids.append(a)
        feats.append(f)
        kinds.append(name)
    return ids, feats, kinds


def _rate(game, me):
    return game._trade_rates(me)


def probabilities(weights, feats, kinds):
    """手ごとの選ぶ確率。重みが全部0なら、行動の種類を同じ確率で選ぶ（交渉の数が多くても、交渉ばかりにならない）"""
    count = {}
    for k in kinds:
        count[k] = count.get(k, 0) + 1
    scores = [sum(weights[i] * x for i, x in f) - math.log(count[k]) for f, k in zip(feats, kinds)]
    top = max(scores)
    exps = [math.exp(x - top) for x in scores]
    total = sum(exps)
    return [x / total for x in exps]


class PolicyAgent:
    """重みを使って手を選ぶAI"""

    def __init__(self, weights=None, seed=None, name="policy"):
        self.weights = list(weights) if weights is not None else [0.0] * N
        self.rng = random.Random(seed)
        self.name = name

    def __call__(self, env):
        if len(env.legal_actions()) == 1:
            return env.legal_actions()[0]
        ids, feats, kinds = candidates(env)
        return self.rng.choices(ids, probabilities(self.weights, feats, kinds))[0]


def save_policy(path, weights, **extra):
    data = {"format": "catan-policy/1", **extra, "weights": {n: round(w, 5) for n, w in zip(NAMES, weights)}}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_policy(path):
    """(重み, ファイルの中身)"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    w = data.get("weights") if isinstance(data, dict) else None
    if not isinstance(w, dict) or set(w) != set(NAMES):
        raise ValueError(f"いまの版の方針のファイルではありません: {path}")
    return [float(w[n]) for n in NAMES], data
