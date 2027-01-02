"""強化学習用のカタン環境（交渉あり・画面なし）

    env = CatanEnv()
    obs = env.reset(seed=0)
    while not env.done:
        action = ...  # env.legal_actions() の中から、env.actor の席の手を選ぶ
        obs, rewards, terminated, truncated, info = env.step(action)

- 全員の番を1つの環境で順に進める。いま決める席は env.actor（席は手番の順で 0, 1, 2, 3）
- 行動は 0..N_ACTIONS-1 の番号。できる行動は env.legal_actions() か env.action_mask()
- 観測は、決める席から見える情報だけを並べた OBS_SIZE 個の小数。中身の位置は OBS_LAYOUT

ルールの処理は対局の画面と同じもの（catan_engine.py と catan_table.py）を使う。
交渉は、学習しやすいように次の順番に決めてある。
  1. 手番の人が、全員に「give を出して get をもらう」と提案する
  2. ほかの人が、手番の人の次の席から順に「受ける・断る・逆提案」で返事をする
  3. 手番の人が、受けた人か逆提案した人から1人を選んで成立させる。だれも選ばなくてもよい
"""

import random
import sys
from itertools import combinations_with_replacement
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "catan") not in sys.path:
    sys.path.insert(0, str(ROOT / "catan"))

from board_code import decode, encode
from catan_engine import CITY, DEV_CARDS, RESOURCES, ActionPrompt, ActionType, Color, Player, build_map
from catan_log import Geometry
from catan_table import Table, TableLog, custom_map
from negibot2 import HandTracker
from negotiator import NegiTrader, covers

MAX_SEATS = 4  # 3人戦でも、観測の大きさは4人分のまま（いない席は0）

# ============================================================ 盤の番号
_MAP = build_map(rng=random.Random(0))
TILES = tuple(_MAP.land_tiles)  # タイル番号 -> 座標
TILE_INDEX = {c: i for i, c in enumerate(TILES)}
N_NODES = len(_MAP.land_nodes)
EDGES = tuple(
    sorted(
        {
            tuple(sorted((ring[k], ring[k - 1])))
            for t in _MAP.land_tiles.values()
            for ring in [list(t.nodes.values())]
            for k in range(6)
        }
    )
)
EDGE_INDEX = {e: i for i, e in enumerate(EDGES)}


# ============================================================ 行動の番号
def _bags(size):
    return [tuple(c.count(r) for r in range(5)) for c in combinations_with_replacement(range(5), size)]


# 交渉で出せる交換 (give, get)。1〜2枚と1〜2枚で、同じ資源は両側に入らない
TRADES = tuple(
    (give, get)
    for give in _bags(1) + _bags(2)
    for get in _bags(1) + _bags(2)
    if not any(a and b for a, b in zip(give, get))
)
_TRADES_BY_GIVE = {}
for _i, (_give, _) in enumerate(TRADES):
    _TRADES_BY_GIVE.setdefault(_give, []).append(_i)

_YOP = [(a, b) for i, a in enumerate(RESOURCES) for b in RESOURCES[i:]] + [(r,) for r in RESOURCES]
_BANK = [(a, b) for a in RESOURCES for b in RESOURCES if a != b]

# 行動の種類ごとの (名前, 値の一覧)。この順に番号を振る
_GROUPS = (
    ("roll", [None]),
    ("end", [None]),
    ("settlement", list(range(N_NODES))),  # 頂点
    ("city", list(range(N_NODES))),  # 頂点
    ("road", list(EDGES)),  # 辺（両端の頂点）
    ("buy_dev", [None]),
    ("knight", [None]),
    ("road_building", [None]),
    ("year_of_plenty", _YOP),
    ("monopoly", list(RESOURCES)),
    ("discard", list(RESOURCES)),
    ("robber", [(t, k) for t in range(len(TILES)) for k in range(MAX_SEATS)]),  # (タイル, 奪う相手)。0 は奪わない
    ("bank", _BANK),  # (出す資源, もらう資源)
    ("offer", list(TRADES)),  # 手番の人の提案。返事のときは逆提案
    ("accept", [None]),
    ("reject", [None]),
    ("confirm", list(range(1, MAX_SEATS))),  # 成立させる相手
    ("cancel", [None]),
)
ACTIONS = tuple((name, value) for name, values in _GROUPS for value in values)
N_ACTIONS = len(ACTIONS)
ACTION_ID = {a: i for i, a in enumerate(ACTIONS)}
OFFER0 = ACTION_ID["offer", TRADES[0]]
ACCEPT, REJECT, CANCEL = ACTION_ID["accept", None], ACTION_ID["reject", None], ACTION_ID["cancel", None]

_SIMPLE = {
    ActionType.ROLL: "roll",
    ActionType.END_TURN: "end",
    ActionType.BUILD_SETTLEMENT: "settlement",
    ActionType.BUILD_CITY: "city",
    ActionType.BUILD_ROAD: "road",
    ActionType.BUY_DEVELOPMENT_CARD: "buy_dev",
    ActionType.PLAY_KNIGHT_CARD: "knight",
    ActionType.PLAY_ROAD_BUILDING: "road_building",
    ActionType.PLAY_YEAR_OF_PLENTY: "year_of_plenty",
    ActionType.PLAY_MONOPOLY: "monopoly",
    ActionType.DISCARD_RESOURCE: "discard",
}


def action_text(action):
    """行動の番号を、読める文にする"""
    name, value = ACTIONS[action]
    if name == "offer":
        return "offer " + " -> ".join(
            "+".join(f"{r}*{k}" for r, k in zip(RESOURCES, part) if k) for part in value
        )
    return name if value is None else f"{name} {value}"


# ============================================================ 観測の並び
PHASES = ("settlement", "first_road", "before_roll", "main", "free_road", "discard", "robber", "reply", "choose")
_REPLIES = ("wait", "yes", "no", "counter")
_PLAYER = 20  # 1人分の公開情報の数


def _layout():
    sizes = (
        ("tiles", len(TILES) * 9),  # 資源（木土羊麦鉄・砂漠）, 数字, 出やすさ, 盗賊
        ("ports", N_NODES * 6),  # 頂点ごとの港（木土羊麦鉄・3:1）
        ("nodes", N_NODES * MAX_SEATS * 2),  # 席ごとの 開拓地, 都市
        ("roads", len(EDGES) * MAX_SEATS),
        ("players", MAX_SEATS * _PLAYER),
        ("hand", 5),  # 自分の資源カード
        ("devs", 5),  # 自分の発展カード（騎士・発見・独占・街道・勝利点）
        ("me", 3),  # 自分の本当の得点, この番に騎士を使ったか（free_knights なら0）, 捨てる残り枚数
        ("bank", 6),  # 銀行の資源, 発展カードの山
        ("phase", len(PHASES)),
        ("turn", MAX_SEATS + 3),  # 手番の席, 提案できる残り回数, 進んだターン, 残りの無料の道
        ("offer", 10),  # いまの提案の give, get（手番の人から見た向き）
        ("replies", MAX_SEATS * 14),  # 席ごとの 返事, 逆提案の give, get（逆提案した人から見た向き）
    )
    out, start = {}, 0
    for name, size in sizes:
        out[name] = slice(start, start + size)
        start += size
    return out, start


OBS_LAYOUT, OBS_SIZE = _layout()


class _Seat(Player):
    """環境の外から動かす席"""


class _ReplayLog(TableLog):
    """再生アプリの形式の記録。ファイルには書かず、中身だけを渡す"""

    def save(self):
        pass

    def export(self):
        return {**self.data, "geometry": self.geo.to_json()}


# 対局が終わったときの、席ごとの戦い方の数字
PLAY_KEYS = ("settlements", "cities", "roads", "devs", "knights", "bank", "longest_road", "largest_army")


# ============================================================ 環境
class CatanEnv:
    def __init__(
        self,
        num_players=4,
        negotiation=True,
        counter_offers=True,
        max_offers=2,
        max_turns=500,
        vps_to_win=10,
        early_dev=False,
        free_knights=False,
        vp_reward=0.0,
        logger=None,
        replay_every=0,
        board=None,
        placement=None,
    ):
        """
        negotiation: False なら、交渉なし
        counter_offers: False なら、返事は「受ける・断る」だけ
        max_offers: 1ターンに提案できる回数
        max_turns: このターン数で打ち切る（全員の番を合わせて数える）
        vps_to_win: 勝つのに必要な点。小さくすると短い対局になる
        early_dev: True なら、サイコロを振る前にも発展カードを使える
        free_knights: True なら、騎士を1ターンに何枚でも使える（ほかの発展カードは、いつも何枚でも使える）
        vp_reward: 得点が1点増えるごとの報酬（減ると同じだけ引く）。0 なら勝ち負けだけ
        logger: RunLogger など。対局が終わるたびに logger.write(記録) を呼ぶ
        replay_every: この対局数ごとに、再生アプリの形式の記録も残す（0 なら残さない）
        board: 盤コード。毎回その盤で対局する（サイコロと発展カードの山は seed で変わる）。None なら対局ごとに違う盤
        placement: 初期配置（最初の開拓地2つと道2本）の決め方。None なら、ほかの手と同じように外から選ぶ。
            "auto" なら NegiBot2 が全員分を置き、最初のサイコロから始まる（盤が同じなら、置く場所もいつも同じ）。
            行動の番号のリスト（env.placed の形）なら、そのとおりに置く
        """
        if num_players not in (3, 4):
            raise ValueError("人数は3人か4人です")
        self.n = num_players
        self.negotiation, self.counter_offers = negotiation, counter_offers
        self.max_offers, self.max_turns, self.vps_to_win = max_offers, max_turns, vps_to_win
        self.early_dev, self.free_knights = early_dev, free_knights
        self.vp_reward = vp_reward
        self.logger, self.replay_every = logger, replay_every
        self._board = None if board is None else custom_map(*decode(board))
        self.board = None if board is None else _code(self._board)
        if isinstance(placement, str) and placement != "auto":
            raise ValueError('placement は None か "auto" か、行動の番号のリストです')
        self.placement = placement
        self._auto = None  # 盤が決まっているときに、NegiBot2 が置いた場所を覚えておく
        self.games = 0
        self.table = None

    @property
    def config(self):
        keys = ("negotiation", "counter_offers", "max_offers", "max_turns", "vps_to_win", "early_dev", "free_knights", "board", "placement")
        return {"num_players": self.n, **{k: getattr(self, k) for k in keys}}

    # ---- 対局を始める
    def reset(self, seed=None, names=None, replay=None):
        """新しい対局を始めて、最初に決める席の観測を返す。seed が同じなら、盤もサイコロも同じになる"""
        self.seed = random.SystemRandom().randrange(2**32) if seed is None else seed
        self.names = list(names) if names else [f"P{i}" for i in range(self.n)]
        if len(self.names) != self.n:
            raise ValueError("名前の数が人数と合いません")
        self.games += 1
        if replay is None:
            replay = bool(self.replay_every) and (self.games - 1) % self.replay_every == 0

        seats = [{"name": "", "ai": False} for _ in range(self.n)]
        # 盤とサイコロの乱数を分ける
        board = self._board or build_map(rng=random.Random(f"board-{self.seed}"))
        players = [_Seat(c) for c in list(Color)[: self.n]]
        self.table = Table(
            seats, keep_log=False, seed=self.seed, game_players=players, catan_map=board, nego=self.negotiation,
            early_dev=self.early_dev, free_knights=self.free_knights,
        )  # fmt: skip
        # 卓の提案の上限（いたずら対策）で、max_offers より先に止まらないようにする
        self.table.MAX_PLAYER_TURN_OFFERS = self.max_offers
        self.table.MAX_TURN_OFFERS = self.max_offers * self.n
        self.game, self.state = self.table.game, self.table.state
        self.game.vps_to_win = self.vps_to_win
        self.table.public = _NoTracker()  # 代わりに self.tracker を使う
        self.tracker = HandTracker(self.game, -1)
        for i, s in enumerate(self.table.seats):
            s["name"] = self.names[i]
        if replay:
            log = self.table.log = _ReplayLog(self.game, dict(zip(self.state.colors, self.names)), "強化学習")
            log.data.update(earlyDev=self.early_dev, freeKnights=self.free_knights, freeDevs=True)

        self.offer = None  # 返事を待っている提案
        self.waiting = []  # まだ返事をしていない席
        self.counters = {}  # 席 -> 逆提案
        self.turns = 0
        self.terminated = self.truncated = False
        self.winner = None
        self.actions = []
        self.stats = {k: [0] * self.n for k in ("offers", "counters", "trades")}
        self.bank_trades = [0] * self.n
        self._static = self._static_obs(board)
        self._refresh()
        self.placed = []  # 環境が置いた初期配置（外から選んだときは空）
        if self.placement is not None:
            self._place()
        self._vps = self.vps()
        return self.observe()

    def _place(self):
        """初期配置を最後まで進める"""
        plan = self._auto if self.placement == "auto" else self.placement
        bots = []
        if plan is None:
            bots = [NegiTrader(c) for c in self.state.colors]
            for b in bots:
                b.before(self.game)
        while self.phase in ("settlement", "first_road"):
            if bots:
                action = self.encode(bots[self.actor].decide(self.game, self.game.playable_actions))
                for b in bots:
                    b.step(self.game, self._legal[action])
            else:
                action = plan[len(self.placed)] if len(self.placed) < len(plan) else None
                if action not in self._legal:
                    raise ValueError("placement の初期配置が、この盤か人数に合いません")
            self._play(self._legal[action])
            self.placed.append(action)
            self._refresh()
        if self._board is not None:
            self._auto = self.placed

    # ---- いまの状況
    @property
    def done(self):
        return self.terminated or self.truncated

    @property
    def turn(self):
        """手番の席"""
        return self.state.current_turn_index

    def vps(self):
        """全員の本当の得点（伏せた勝利点カードも含む）"""
        ps = self.state.player_state
        return [ps[f"P{i}_ACTUAL_VICTORY_POINTS"] for i in range(self.n)]

    def legal_actions(self):
        """いまできる行動の番号（小さい順）"""
        return self._ids

    def action_mask(self):
        """N_ACTIONS 個の 0/1。できる行動が 1"""
        mask = [0] * N_ACTIONS
        for i in self._ids:
            mask[i] = 1
        return mask

    def info(self):
        return {"actor": self.actor, "phase": self.phase, "turn": self.turns, "vps": self.vps(), "winner": self.winner}

    # ---- 1手進める
    def step(self, action):
        """(次に決める席の観測, 全員の報酬, 勝負がついたか, 打ち切りか, 情報)"""
        if self.table is None or self.done:
            raise ValueError("reset() で新しい対局を始めてください")
        if action not in self._legal:
            raise ValueError(f"いまはできない行動です: {action}")
        action = int(action)
        self.actions.append(action)
        if self.phase == "reply":
            self._reply(action)
        elif self.phase == "choose":
            self._choose(action)
        elif self._legal[action] is None:
            self._propose(action)
        else:
            self._play(self._legal[action])

        self.winner = self.table.winner
        self.terminated = self.winner is not None
        self.truncated = not self.terminated and self.turns >= self.max_turns
        rewards = self._rewards()
        self._refresh()
        if self.done and self.logger is not None:
            self.logger.write(self.record())
        return self.observe(), rewards, self.terminated, self.truncated, self.info()

    def _rewards(self):
        """勝つと +1、負けると -1/(人数-1)。打ち切りは 0"""
        vps = self.vps()
        out = [self.vp_reward * (b - a) for a, b in zip(self._vps, vps)]
        self._vps = vps
        if self.terminated:
            for i in range(self.n):
                out[i] += 1.0 if i == self.winner else -1.0 / (self.n - 1)
        return out

    def _play(self, action):
        self._track(action, lambda: self.table.play(action, validate=False))
        if action.action_type == ActionType.END_TURN:
            self.turns += 1
        elif action.action_type == ActionType.MARITIME_TRADE:
            self.bank_trades[self.turn] += 1

    def _track(self, action, run):
        self.tracker.pending = action
        run()
        self.tracker.update(self.game, None)

    # ---- 交渉
    def _propose(self, action):
        give, get = ACTIONS[action][1]
        me = self.turn
        others = [(me + k) % self.n for k in range(1, self.n)]
        self.offer = self.table.propose(me, others, give, get)
        self.table.made += 1
        self.stats["offers"][me] += 1
        self.waiting, self.counters = others, {}
        self._skip_forced()

    def _reply(self, action):
        q = self.waiting.pop(0)
        if action == ACCEPT:
            self.table.reply(q, self.offer, True)
        elif action == REJECT:
            self.table.reply(q, self.offer, False)
        else:
            give, get = ACTIONS[action][1]
            self.counters[q] = self.table.propose(q, [self.turn], give, get, self.offer)
            self.stats["counters"][q] += 1
        self._skip_forced()

    def _choose(self, action):
        me = self.turn
        if action == CANCEL:
            self.table.given_up.add((me, self.offer.give, self.offer.get))
        else:
            q = (me + ACTIONS[action][1]) % self.n
            picked = self.counters.get(q)
            if picked is None:
                self._track(None, lambda: self.table.confirm(me, self.offer, q))
            else:
                self._track(None, lambda: self.table.reply(me, picked, True))
            self.stats["trades"][me] += 1
            self.stats["trades"][q] += 1
        self._close_offers()

    def _skip_forced(self):
        """断るしかない席には聞かずに進め、選べる相手がいなければ交渉を終える"""
        while self.waiting and self._reply_actions(self.waiting[0]) == [REJECT]:
            self.table.reply(self.waiting.pop(0), self.offer, False)
        if not self.waiting and not self._partners():
            self._close_offers()

    def _close_offers(self):
        for o in self.table.open_offers():
            self.table.close(o, "withdrawn")
        self.offer, self.waiting, self.counters = None, [], {}

    def _partners(self):
        """手番の人が成立させられる相手（手番の人から数えた席）"""
        hand = self.table.hand(self.turn)
        out = []
        for k in range(1, self.n):
            q = (self.turn + k) % self.n
            if self.offer.replies[q] == "yes" or (q in self.counters and covers(hand, self.counters[q].get)):
                out.append(k)
        return out

    def _reply_actions(self, q):
        hand, offer = self.table.hand(q), self.offer
        out = []
        if self.counter_offers:
            same = (offer.get, offer.give)  # これは「受ける」と同じ
            for give, ids in _TRADES_BY_GIVE.items():
                if covers(hand, give):
                    out += [OFFER0 + i for i in ids if TRADES[i] != same]
        if covers(hand, offer.get):
            out.append(ACCEPT)
        out.append(REJECT)
        return out

    def _offer_actions(self):
        t, me = self.table, self.turn
        if t.made >= self.max_offers or not t.can_trade():
            return []
        if not any(sum(t.hand(q)) for q in range(self.n) if q != me):
            return []
        # このターンに成立しなかった提案は、もう一度出せない
        tried = {(o.give, o.get) for o in t.offers if o.frm == me and o.status != "accepted"}
        hand = t.hand(me)
        return [
            OFFER0 + i
            for give, ids in _TRADES_BY_GIVE.items()
            if covers(hand, give)
            for i in ids
            if TRADES[i] not in tried
        ]

    # ---- できる行動
    def _refresh(self):
        """決める席・場面・できる行動を求め直す"""
        if self.waiting:
            self.actor, self.phase = self.waiting[0], "reply"
            self._legal = dict.fromkeys(self._reply_actions(self.actor))
        elif self.offer is not None:
            self.actor, self.phase = self.turn, "choose"
            self._legal = dict.fromkeys([ACTION_ID["confirm", k] for k in self._partners()] + [CANCEL])
        else:
            self.actor, self.phase = self.table.actor, self._game_phase()
            self._legal = {} if self.done else {self.encode(a): a for a in self.game.playable_actions}
            if self.phase == "main" and not self.done:
                self._legal.update(dict.fromkeys(self._offer_actions()))
        self._ids = sorted(self._legal)

    def _game_phase(self):
        s = self.state
        prompt = s.current_prompt
        if prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT:
            return "settlement"
        if prompt == ActionPrompt.BUILD_INITIAL_ROAD:
            return "first_road"
        if prompt == ActionPrompt.DISCARD:
            return "discard"
        if prompt == ActionPrompt.MOVE_ROBBER:
            return "robber"
        if s.is_road_building:
            return "free_road"
        return "main" if s.player_state[f"P{self.turn}_HAS_ROLLED"] else "before_roll"

    def encode(self, action):
        """ルール処理の行動を番号にする"""
        kind, value = action.action_type, action.value
        if kind == ActionType.MOVE_ROBBER:
            coord, victim = value
            k = 0 if victim is None else (self.state.color_to_index[victim] - self.table.actor) % self.n
            return ACTION_ID["robber", (TILE_INDEX[coord], k)]
        if kind == ActionType.MARITIME_TRADE:
            return ACTION_ID["bank", (value[0], value[4])]
        return ACTION_ID[_SIMPLE[kind], value]

    # ---- 観測
    @staticmethod
    def _static_obs(board):
        tiles = []
        for t in board.land_tiles.values():
            kind = [0.0] * 6
            kind[5 if t.resource is None else RESOURCES.index(t.resource)] = 1.0
            n = t.number or 0
            tiles += kind + [n / 12, (6 - abs(7 - n)) / 5 if n else 0.0, 0.0]
        ports = [0.0] * (N_NODES * 6)
        for kind, nodes in board.port_nodes.items():
            for node in nodes:
                ports[node * 6 + (5 if kind is None else RESOURCES.index(kind))] = 1.0
        return tiles + ports

    def observe(self, seat=None):
        """seat から見える情報（省略すると、いま決める席）。席は、seat を0として手番の順に数え直す"""
        me = self.actor if seat is None else seat
        n, s, ps, board = self.n, self.state, self.state.player_state, self.state.board
        obs = self._static + [0.0] * (OBS_SIZE - len(self._static))
        obs[TILE_INDEX[board.robber_coordinate] * 9 + 8] = 1.0
        rel = {c: (i - me) % n for i, c in enumerate(s.colors)}

        base = OBS_LAYOUT["nodes"].start
        for node, (color, kind) in board.buildings.items():
            obs[base + (node * MAX_SEATS + rel[color]) * 2 + (kind == CITY)] = 1.0
        base = OBS_LAYOUT["roads"].start
        for edge, color in board.roads.items():
            obs[base + EDGE_INDEX[edge] * MAX_SEATS + rel[color]] = 1.0

        rest = []
        for k in range(MAX_SEATS):
            if k >= n:
                rest += [0.0] * _PLAYER
                continue
            i = (me + k) % n
            p = f"P{i}_"
            est = self.table.hand(i) if i == me else self.tracker.est[i]
            rest += [
                1.0,  # 席がある
                ps[p + "VICTORY_POINTS"] / 10,  # 見えている得点
                sum(self.table.hand(i)) / 10,
                sum(ps[p + d + "_IN_HAND"] for d in DEV_CARDS) / 5,
                ps[p + "PLAYED_KNIGHT"] / 5,
                ps[p + "PLAYED_YEAR_OF_PLENTY"] / 2,
                ps[p + "PLAYED_MONOPOLY"] / 2,
                ps[p + "PLAYED_ROAD_BUILDING"] / 2,
                ps[p + "LONGEST_ROAD_LENGTH"] / 10,
                float(ps[p + "HAS_ROAD"]),
                float(ps[p + "HAS_ARMY"]),
                ps[p + "ROADS_AVAILABLE"] / 15,
                ps[p + "SETTLEMENTS_AVAILABLE"] / 5,
                ps[p + "CITIES_AVAILABLE"] / 4,
                s.discard_counts[i] / 5,
                *(e / 5 for e in est),  # 手札の推定（自分は本当の枚数）
            ]
        p = f"P{me}_"
        rest += [k / 5 for k in self.table.hand(me)]
        rest += [ps[p + d + "_IN_HAND"] / 5 for d in DEV_CARDS]
        rest += [
            ps[p + "ACTUAL_VICTORY_POINTS"] / 10,
            float(ps[p + "HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"]),
            s.discard_counts[me] / 5,
        ]
        rest += [k / 19 for k in s.resource_freqdeck] + [len(s.development_listdeck) / 25]
        rest += [float(self.phase == x) for x in PHASES]
        turn = (self.turn - me) % n
        rest += [float(turn == k) for k in range(MAX_SEATS)]
        left = self.max_offers - self.table.made if self.negotiation else 0
        rest += [left / max(1, self.max_offers), self.turns / self.max_turns, s.free_roads_available / 2]
        if self.offer is not None:
            rest += [k / 2 for k in self.offer.give + self.offer.get]
            for k in range(MAX_SEATS):
                q = (me + k) % n
                reply = self.offer.replies.get(q) if k < n else None
                rest += [float(reply == x) for x in _REPLIES]
                o = self.counters.get(q) if k < n else None
                rest += [0.0] * 10 if o is None else [c / 2 for c in o.give + o.get]
        obs[OBS_LAYOUT["players"].start : OBS_LAYOUT["players"].start + len(rest)] = rest
        return obs

    # ---- 記録
    def plays(self):
        """席ごとの戦い方の数字（PLAY_KEYS）。初期配置の分も入る"""
        ps = self.state.player_state
        out = {k: [] for k in PLAY_KEYS}
        for i in range(self.n):
            p = f"P{i}_"
            cities = 4 - ps[p + "CITIES_AVAILABLE"]
            row = (
                5 - ps[p + "SETTLEMENTS_AVAILABLE"] + cities,  # 置いた開拓地（都市にしたものも数える）
                cities,
                15 - ps[p + "ROADS_AVAILABLE"],
                sum(ps[p + d + "_IN_HAND"] for d in DEV_CARDS) + sum(ps[p + "PLAYED_" + d] for d in DEV_CARDS[:4]),
                ps[p + "PLAYED_KNIGHT"],
                self.bank_trades[i],
                int(ps[p + "HAS_ROAD"]),
                int(ps[p + "HAS_ARMY"]),
            )
            for k, x in zip(PLAY_KEYS, row):
                out[k].append(x)
        return out

    def record(self):
        """終わった対局の結果。seed・config・actions から、対局をそのまま再現できる"""
        out = {
            "seed": self.seed,
            "config": {**self.config, "placement": self.placed or self.placement},
            "board": _code(self.state.board.map),
            "players": self.names,
            "result": "win" if self.terminated else "turn_limit",
            "winner": self.winner,
            "vps": self.vps(),
            "turns": self.turns,
            **self.stats,
            "plays": self.plays(),
            "actions": self.actions,
        }
        if self.table.log is not None:
            out["replay"] = self.table.log.export()
        return out


class _NoTracker:
    def update(self, game, action):
        pass


def _code(board):
    """盤の盤コード"""
    geo = Geometry(board)
    return encode([[t["r"], t["n"]] for t in geo.board()], geo.ports)


def random_board(seed=None):
    """くじで作った盤の盤コード"""
    return _code(build_map(rng=random.Random(seed)))


def replay_steps(record):
    """actions.jsonl の1行から対局を再現する。1手ごとに (環境, 打つ手) を返すので、観測を作り直せる"""
    env = CatanEnv(**record["config"])
    env.reset(record["seed"], record["players"])
    for action in record["actions"]:
        yield env, action
        env.step(action)


# ============================================================ 1人だけを学習させるときの形
class SingleAgentEnv:
    """1席だけを外から動かし、ほかの席は opponents が動かす。使い方は Gymnasium の環境と同じ

    opponents: 「環境を受け取って行動の番号を返すもの」のリスト（agents.py にあるものなど）
    seat: 学習する席。None なら対局ごとにくじで決める
    """

    def __init__(self, opponents, seat=None, name="learner", **kwargs):
        self.env = CatanEnv(num_players=len(opponents) + 1, **kwargs)
        self.opponents, self.fixed_seat, self.name = list(opponents), seat, name
        self.rng = random.Random()

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        n = self.env.n
        self.seat = self.rng.randrange(n) if self.fixed_seat is None else self.fixed_seat
        order = list(self.opponents)
        order.insert(self.seat, None)
        self.players = order
        self.env.reset(self.rng.randrange(2**32), [self.name if a is None else agent_name(a) for a in order])
        start_agents(self.env, order)
        self._run([0.0] * n)
        return self.env.observe(self.seat), self._info()

    def step(self, action):
        _, rewards, *_ = self.env.step(action)
        reward = self._run(rewards)
        e = self.env
        return e.observe(self.seat), reward, e.terminated, e.truncated, self._info()

    def _run(self, rewards):
        """自分が決める番か、対局の終わりまで進める"""
        total = rewards[self.seat]
        while not self.env.done and self.env.actor != self.seat:
            _, rewards, *_ = self.env.step(self.players[self.env.actor](self.env))
            total += rewards[self.seat]
        return total

    def legal_actions(self):
        return self.env.legal_actions()

    def action_mask(self):
        return self.env.action_mask()

    def _info(self):
        return {**self.env.info(), "seat": self.seat, "action_mask": self.env.action_mask()}


def agent_name(agent):
    return getattr(agent, "name", None) or getattr(agent, "__name__", type(agent).__name__)


def start_agents(env, agents):
    """対局の始めに準備がいる相手（NegiBot2 など）に、席を伝える"""
    for seat, agent in enumerate(agents):
        if hasattr(agent, "start"):
            agent.start(env, seat)
