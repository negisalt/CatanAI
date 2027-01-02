"""Catanatron 互換の標準ライブラリ製カタンルールエンジン

外部パッケージ（catanatron 等）に一切依存せず、Python 標準ライブラリのみで
標準カタン（3〜4人戦）の盤面生成・ルール進行・合法手生成・勝敗判定を行う。

公式ルール準拠:
  - 最長交易路: 相手の開拓地による分断・終端を正確に扱い、5本未満や同点時の保持者を正しく更新
  - 勝利判定: 自分のターン中にのみ勝利が確定する
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
import math
import random
import secrets
import string
from typing import NamedTuple


# ============================================================ 定数・列挙型
RESOURCES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
RESOURCE_INDEX = {r: i for i, r in enumerate(RESOURCES)}

SETTLEMENT = "SETTLEMENT"
CITY = "CITY"
ROAD = "ROAD"

DEV_CARDS = ("KNIGHT", "YEAR_OF_PLENTY", "MONOPOLY", "ROAD_BUILDING", "VICTORY_POINT")
DEV_COUNTS = {
    "KNIGHT": 14,
    "YEAR_OF_PLENTY": 2,
    "MONOPOLY": 2,
    "ROAD_BUILDING": 2,
    "VICTORY_POINT": 5,
}

COSTS = {
    ROAD: (1, 1, 0, 0, 0),
    SETTLEMENT: (1, 1, 1, 1, 0),
    CITY: (0, 0, 0, 2, 3),
    "DEV": (0, 0, 1, 1, 1),
}

BANK_INITIAL = 19
MAX_ROADS = 15
MAX_SETTLEMENTS = 5
MAX_CITIES = 4


class Color(Enum):
    RED = "RED"
    BLUE = "BLUE"
    ORANGE = "ORANGE"
    WHITE = "WHITE"


class ActionType(Enum):
    ROLL = "ROLL"
    MOVE_ROBBER = "MOVE_ROBBER"
    DISCARD_RESOURCE = "DISCARD_RESOURCE"
    BUILD_ROAD = "BUILD_ROAD"
    BUILD_SETTLEMENT = "BUILD_SETTLEMENT"
    BUILD_CITY = "BUILD_CITY"
    BUY_DEVELOPMENT_CARD = "BUY_DEVELOPMENT_CARD"
    PLAY_KNIGHT_CARD = "PLAY_KNIGHT_CARD"
    PLAY_YEAR_OF_PLENTY = "PLAY_YEAR_OF_PLENTY"
    PLAY_MONOPOLY = "PLAY_MONOPOLY"
    PLAY_ROAD_BUILDING = "PLAY_ROAD_BUILDING"
    MARITIME_TRADE = "MARITIME_TRADE"
    OFFER_TRADE = "OFFER_TRADE"
    ACCEPT_TRADE = "ACCEPT_TRADE"
    REJECT_TRADE = "REJECT_TRADE"
    CONFIRM_TRADE = "CONFIRM_TRADE"
    CANCEL_TRADE = "CANCEL_TRADE"
    END_TURN = "END_TURN"


class ActionPrompt(Enum):
    BUILD_INITIAL_SETTLEMENT = "BUILD_INITIAL_SETTLEMENT"
    BUILD_INITIAL_ROAD = "BUILD_INITIAL_ROAD"
    PLAY_TURN = "PLAY_TURN"
    DISCARD = "DISCARD"
    MOVE_ROBBER = "MOVE_ROBBER"
    DECIDE_TRADE = "DECIDE_TRADE"
    DECIDE_ACCEPTEES = "DECIDE_ACCEPTEES"


class NodeRef(Enum):
    NORTH = "NORTH"
    NORTHEAST = "NORTHEAST"
    SOUTHEAST = "SOUTHEAST"
    SOUTH = "SOUTH"
    SOUTHWEST = "SOUTHWEST"
    NORTHWEST = "NORTHWEST"


CORNER_ORDER = (
    NodeRef.NORTHEAST,
    NodeRef.SOUTHEAST,
    NodeRef.SOUTH,
    NodeRef.SOUTHWEST,
    NodeRef.NORTHWEST,
    NodeRef.NORTH,
)

PORT_DIRECTION_TO_NODEREFS = {
    "EAST": (NodeRef.NORTHEAST, NodeRef.SOUTHEAST),
    "WEST": (NodeRef.NORTHWEST, NodeRef.SOUTHWEST),
    "NORTHEAST": (NodeRef.NORTH, NodeRef.NORTHEAST),
    "SOUTHWEST": (NodeRef.SOUTH, NodeRef.SOUTHWEST),
    "NORTHWEST": (NodeRef.NORTH, NodeRef.NORTHWEST),
    "SOUTHEAST": (NodeRef.SOUTH, NodeRef.SOUTHEAST),
}


class Action(NamedTuple):
    color: Color
    action_type: ActionType
    value: object = None


class ActionRecord(NamedTuple):
    action: Action
    result: object = None


def number_probability(number: int | None) -> float:
    if number is None:
        return 0.0
    return (6 - abs(7 - number)) / 36.0


def _edge(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


# ============================================================ 盤面トポロジー・マップ生成
class LandTile:
    def __init__(self, tile_id: int, resource: str | None, number: int | None, nodes: dict[NodeRef, int]):
        self.id = tile_id
        self.resource = resource
        self.number = number
        self.nodes = nodes


class Port:
    def __init__(self, port_id: int, resource: str | None, direction: str, nodes: dict[NodeRef, int]):
        self.id = port_id
        self.resource = resource
        self.direction = direction
        self.nodes = nodes


class _StaticGraph:
    def __init__(self, adj: dict[int, tuple[int, ...]]):
        self._adj = adj
        self.nodes = tuple(sorted(adj))

    def neighbors(self, node: int) -> tuple[int, ...]:
        return self._adj[node]


# 標準カタン盤面の19枚の陸地タイル（キューブ座標 x + y + z = 0）
_LAND_COORDS: tuple[tuple[int, int, int], ...] = (
    # z = -2 (row 0, 3枚)
    (0, 2, -2), (1, 1, -2), (2, 0, -2),
    # z = -1 (row 1, 4枚)
    (-1, 2, -1), (0, 1, -1), (1, 0, -1), (2, -1, -1),
    # z = 0 (row 2, 5枚)
    (-2, 2, 0), (-1, 1, 0), (0, 0, 0), (1, -1, 0), (2, -2, 0),
    # z = 1 (row 3, 4枚)
    (-2, 1, 1), (-1, 0, 1), (0, -1, 1), (1, -2, 1),
    # z = 2 (row 4, 3枚)
    (-2, 0, 2), (-1, -1, 2), (0, -2, 2),
)

# 標準カタン盤面の9つの港（海タイルのキューブ座標, 陸を向く方角）
_PORT_SPECS: tuple[tuple[tuple[int, int, int], str], ...] = (
    ((0, 3, -3), "SOUTHEAST"),
    ((2, 1, -3), "SOUTHWEST"),
    ((3, -1, -2), "SOUTHWEST"),
    ((3, -3, 0), "WEST"),
    ((1, -3, 2), "NORTHWEST"),
    ((-1, -2, 3), "NORTHWEST"),
    ((-3, 0, 3), "NORTHEAST"),
    ((-3, 2, 1), "EAST"),
    ((-2, 3, -1), "EAST"),
)


def _hex_center(coord: tuple[int, int, int]) -> tuple[float, float]:
    """キューブ座標 (x, y, z) から平面上の中心 (cx, cy) を求める"""
    x, y, z = coord
    cx = (x - y) * math.sqrt(3) / 2.0
    cy = z * 1.5
    return cx, cy


def _build_static_geometry():
    """54個の陸地頂点と72本の辺、各タイル・港の頂点割り当てを構築する"""
    pos_to_id: dict[tuple[int, int], int] = {}
    tile_nodes: dict[tuple[int, int, int], dict[NodeRef, int]] = {}
    adj_sets: dict[int, set[int]] = {}

    def corner_pos(cx: float, cy: float, k: int) -> tuple[int, int]:
        angle = math.radians(60 * k - 30)
        px = cx + math.cos(angle)
        py = cy + math.sin(angle)
        return (round(px * 1000), round(py * 1000))

    # 陸地タイルの頂点（0..53）を登録
    for coord in _LAND_COORDS:
        cx, cy = _hex_center(coord)
        nodes: dict[NodeRef, int] = {}
        ids: list[int] = []
        for k, ref in enumerate(CORNER_ORDER):
            key = corner_pos(cx, cy, k)
            nid = pos_to_id.get(key)
            if nid is None:
                nid = len(pos_to_id)
                pos_to_id[key] = nid
                adj_sets[nid] = set()
            nodes[ref] = nid
            ids.append(nid)
        tile_nodes[coord] = nodes
        for a, b in zip(ids, ids[1:] + ids[:1]):
            adj_sets[a].add(b)
            adj_sets[b].add(a)

    # 港タイルの頂点（陸に接する2頂点は既存の陸地頂点IDと一致する）
    port_nodes_map: dict[tuple[int, int, int], dict[NodeRef, int]] = {}
    for coord, direction in _PORT_SPECS:
        cx, cy = _hex_center(coord)
        nodes = {}
        for k, ref in enumerate(CORNER_ORDER):
            key = corner_pos(cx, cy, k)
            if key in pos_to_id:
                nodes[ref] = pos_to_id[key]
        port_nodes_map[coord] = nodes

    graph = _StaticGraph({n: tuple(sorted(nbrs)) for n, nbrs in adj_sets.items()})
    return tile_nodes, port_nodes_map, graph


_TILE_NODE_MAP, _PORT_NODE_MAP, STATIC_GRAPH = _build_static_geometry()


@dataclass(frozen=True)
class MapTemplate:
    numbers: tuple[int, ...]
    port_resources: tuple[str | None, ...]
    tile_resources: tuple[str | None, ...]
    topology: dict[tuple[int, int, int], object]


def _make_base_template() -> MapTemplate:
    topology: dict[tuple[int, int, int], object] = {}
    for coord in _LAND_COORDS:
        topology[coord] = LandTile
    for coord, direction in _PORT_SPECS:
        topology[coord] = (Port, direction)
    return MapTemplate(
        numbers=(2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12),
        port_resources=(None, None, None, None, "WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"),
        tile_resources=(
            "WOOD", "WOOD", "WOOD", "WOOD",
            "BRICK", "BRICK", "BRICK",
            "SHEEP", "SHEEP", "SHEEP", "SHEEP",
            "WHEAT", "WHEAT", "WHEAT", "WHEAT",
            "ORE", "ORE", "ORE",
            None,
        ),
        topology=topology,
    )


BASE_MAP_TEMPLATE = _make_base_template()


_LAND_ADJ: dict[tuple[int, int, int], tuple[tuple[int, int, int], ...]] = {
    c: tuple(
        d for d in _LAND_COORDS
        if max(abs(c[0] - d[0]), abs(c[1] - d[1]), abs(c[2] - d[2])) == 1
    )
    for c in _LAND_COORDS
}


def _has_adjacent_red(land_coords: list[tuple[int, int, int]], numbers: list[int]) -> bool:
    """赤数字（6・8）が隣り合っているか判定する"""
    num_by_coord = dict(zip(land_coords, reversed(numbers)))
    for coord, num in num_by_coord.items():
        if num in (6, 8):
            if any(num_by_coord.get(nbr) in (6, 8) for nbr in _LAND_ADJ[coord]):
                return True
    return False


def initialize_tiles(
    template: MapTemplate,
    shuffled_numbers_param: list[int] | None = None,
    shuffled_port_resources_param: list[str | None] | None = None,
    shuffled_tile_resources_param: list[str | None] | None = None,
    number_placement: str = "random",
    rng: random.Random | None = None,
) -> dict[tuple[int, int, int], LandTile | Port]:
    r = rng if rng is not None else secrets.SystemRandom()
    numbers = list(template.numbers) if shuffled_numbers_param is None else list(shuffled_numbers_param)
    port_res = list(template.port_resources) if shuffled_port_resources_param is None else list(shuffled_port_resources_param)
    tile_res = list(template.tile_resources) if shuffled_tile_resources_param is None else list(shuffled_tile_resources_param)

    if shuffled_port_resources_param is None:
        r.shuffle(port_res)
    if shuffled_tile_resources_param is None:
        r.shuffle(tile_res)
    if shuffled_numbers_param is None:
        # 砂漠以外の陸地座標を特定し、6と8が隣接しない配置になるまでシャッフルする
        land_coords = [c for c, spec in template.topology.items() if spec is LandTile]
        numbered_coords = [c for c, res in zip(land_coords, reversed(tile_res)) if res is not None]
        while True:
            r.shuffle(numbers)
            if not _has_adjacent_red(numbered_coords, numbers):
                break

    tiles: dict[tuple[int, int, int], LandTile | Port] = {}
    tile_id = 0
    port_id = 0
    for coord, spec in template.topology.items():
        if spec is LandTile:
            res = tile_res.pop()
            num = None if res is None else numbers.pop()
            tiles[coord] = LandTile(tile_id, res, num, dict(_TILE_NODE_MAP[coord]))
            tile_id += 1
        elif isinstance(spec, tuple) and spec[0] is Port:
            direction = spec[1]
            res = port_res.pop()
            tiles[coord] = Port(port_id, res, direction, dict(_PORT_NODE_MAP[coord]))
            port_id += 1
    return tiles


class CatanMap:
    def __init__(self, tiles: dict[tuple[int, int, int], LandTile | Port]):
        self.tiles = tiles
        self.land_tiles: dict[tuple[int, int, int], LandTile] = {}
        self.ports_by_id: dict[int, Port] = {}
        self.land_nodes: frozenset[int] = frozenset(STATIC_GRAPH.nodes)
        self.port_nodes: dict[str | None, set[int]] = {}
        self.node_production: dict[int, dict[str, float]] = {n: {} for n in self.land_nodes}

        for coord, tile in tiles.items():
            if isinstance(tile, LandTile):
                self.land_tiles[coord] = tile
                if tile.resource is not None:
                    prob = number_probability(tile.number)
                    for n in tile.nodes.values():
                        prod = self.node_production[n]
                        prod[tile.resource] = prod.get(tile.resource, 0.0) + prob
            elif isinstance(tile, Port):
                self.ports_by_id[tile.id] = tile
                refs = PORT_DIRECTION_TO_NODEREFS[tile.direction]
                pnodes = self.port_nodes.setdefault(tile.resource, set())
                for ref in refs:
                    pnodes.add(tile.nodes[ref])

    @staticmethod
    def from_tiles(tiles: dict[tuple[int, int, int], LandTile | Port]) -> CatanMap:
        return CatanMap(tiles)


def build_map(template_name: str = "BASE", rng: random.Random | None = None) -> CatanMap:
    if template_name != "BASE":
        raise ValueError(f"Unsupported map template: {template_name}")
    return CatanMap.from_tiles(initialize_tiles(BASE_MAP_TEMPLATE, rng=rng))


# ============================================================ プレイヤー基底クラス
class Player:
    IS_BOT = True

    def __init__(self, color: Color, is_bot: bool | None = None):
        self.color = color
        self.is_bot = self.IS_BOT if is_bot is None else is_bot

    def before(self, game: Game) -> None:
        pass

    def step(self, game: Game, action: Action) -> None:
        pass

    def decide(self, game: Game, playable_actions: list[Action]) -> Action:
        raise NotImplementedError


# ============================================================ 最長交易路の計算
def compute_longest_road(
    roads: list[tuple[int, int]],
    buildings: dict[int, tuple[Color, str]],
    color: Color,
) -> int:
    """公式ルール準拠の最長交易路長（相手の開拓地/都市で分断される）"""
    adj: dict[int, list[int]] = {}
    for a, b in roads:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    blocked = {n for n in adj if n in buildings and buildings[n][0] != color}
    best = 0
    used: set[tuple[int, int]] = set()

    def walk(node: int, length: int) -> None:
        nonlocal best
        if length > best:
            best = length
        if length and node in blocked:
            return
        for nxt in adj[node]:
            e = _edge(node, nxt)
            if e not in used:
                used.add(e)
                walk(nxt, length + 1)
                used.discard(e)

    for start in adj:
        walk(start, 0)
    return best


# ============================================================ 盤面・状態・ゲーム本体
class Board:
    def __init__(self, catan_map: CatanMap, colors: tuple[Color, ...]):
        self.map = catan_map
        self.buildings: dict[int, tuple[Color, str]] = {}
        self.roads: dict[tuple[int, int], Color] = {}
        self.robber_coordinate = next(
            (c for c, t in catan_map.land_tiles.items() if t.resource is None),
            next(iter(catan_map.land_tiles)),
        )
        self.road_color: Color | None = None
        self.road_length: int = 0
        self.road_lengths: dict[Color, int] = {c: 0 for c in colors}


class State:
    def __init__(
        self,
        players: list[Player],
        catan_map: CatanMap,
        rng: random.Random,
        dev_counts: list[int] | None = None,
        bank: list[int] | None = None,
    ):
        self.players = list(players)
        rng.shuffle(self.players)
        self.colors: tuple[Color, ...] = tuple(p.color for p in self.players)
        self.color_to_index: dict[Color, int] = {c: i for i, c in enumerate(self.colors)}
        self.board = Board(catan_map, self.colors)
        self.buildings_by_color: dict[Color, dict[str, list]] = {
            c: {SETTLEMENT: [], CITY: [], ROAD: []} for c in self.colors
        }
        self.resource_freqdeck: list[int] = list(bank) if bank is not None else [BANK_INITIAL] * 5
        self.development_listdeck: list[str] = [
            card
            for card, count in zip(DEV_CARDS, dev_counts if dev_counts is not None else DEV_COUNTS.values())
            for _ in range(count)
        ]
        rng.shuffle(self.development_listdeck)

        self.player_state: dict[str, object] = {}
        for i in range(len(self.players)):
            for r in RESOURCES:
                self.player_state[f"P{i}_{r}_IN_HAND"] = 0
            for d in DEV_CARDS:
                self.player_state[f"P{i}_{d}_IN_HAND"] = 0
            for d in DEV_CARDS[:4]:
                self.player_state[f"P{i}_PLAYED_{d}"] = 0
            self.player_state[f"P{i}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"] = False
            self.player_state[f"P{i}_HAS_ROLLED"] = False
            self.player_state[f"P{i}_HAS_ROAD"] = False
            self.player_state[f"P{i}_HAS_ARMY"] = False
            self.player_state[f"P{i}_LONGEST_ROAD_LENGTH"] = 0
            self.player_state[f"P{i}_VICTORY_POINTS"] = 0
            self.player_state[f"P{i}_ACTUAL_VICTORY_POINTS"] = 0
            self.player_state[f"P{i}_ROADS_AVAILABLE"] = MAX_ROADS
            self.player_state[f"P{i}_SETTLEMENTS_AVAILABLE"] = MAX_SETTLEMENTS
            self.player_state[f"P{i}_CITIES_AVAILABLE"] = MAX_CITIES

        self.action_records: list[ActionRecord] = []
        self.current_turn_index: int = 0
        self.current_player_index: int = 0
        self.current_prompt: ActionPrompt = ActionPrompt.BUILD_INITIAL_SETTLEMENT
        self.is_initial_build_phase: bool = True
        self.is_road_building: bool = False
        self.free_roads_available: int = 0
        self.discard_counts: list[int] = [0] * len(self.players)

        # 内部管理用
        self._setup_order: list[int] = list(range(len(self.players))) + list(range(len(self.players) - 1, -1, -1))
        self._setup_step: int = 0
        self._last_initial_settlement: int | None = None
        self._bought_this_turn: Counter[str] = Counter()
        self._army_holder: int | None = None

    def current_color(self) -> Color:
        return self.colors[self.current_player_index]

    def current_player(self) -> Player:
        return self.players[self.current_player_index]


class Game:
    def __init__(
        self,
        players: list[Player],
        seed: int | None = None,
        discard_limit: int = 7,
        vps_to_win: int = 10,
        catan_map: CatanMap | None = None,
        friendly_robber: bool = False,
        dev_counts: list[int] | None = None,
        bank: list[int] | None = None,
        early_dev: bool = True,
        dev_limit: str | None = "all",
    ):
        """dev_counts は発展カードの枚数（DEV_CARDS の順）、bank は銀行の資源の枚数（RESOURCES の順）。なければ標準の枚数
        early_dev=False なら、サイコロを振る前は発展カードを使えない（公式ルールでは使える）
        dev_limit は1ターンに1枚までのもの。"all" は発展カード全部を合わせて（公式ルール）、"knight" は騎士だけ、None は制限なし"""
        self.rng = random.Random(seed) if seed is not None else secrets.SystemRandom()
        self.id = "".join(self.rng.choices(string.ascii_lowercase + string.digits, k=8))
        self.discard_limit = discard_limit
        self.vps_to_win = vps_to_win
        self.friendly_robber = friendly_robber
        self.early_dev = early_dev
        self.dev_limit = dev_limit
        cmap = catan_map if catan_map is not None else build_map("BASE", rng=self.rng)
        self.state = State(players, cmap, self.rng, dev_counts, bank)
        for p in self.state.players:
            p.before(self)
        self.playable_actions: list[Action] = self._generate_playable_actions()

    def winning_color(self) -> Color | None:
        i = self.state.current_turn_index
        if self.state.player_state[f"P{i}_ACTUAL_VICTORY_POINTS"] >= self.vps_to_win:
            return self.state.colors[i]
        return None

    def play_tick(self, decide_fn=None) -> ActionRecord:
        player = self.state.current_player()
        actions = self.playable_actions
        if decide_fn is not None:
            action = decide_fn(player, self, actions)
        else:
            action = player.decide(self, actions)
        for p in self.state.players:
            p.step(self, action)
        return self.execute(action, validate_action=False)

    # ---- 行動の実行
    def execute(
        self,
        action: Action,
        validate_action: bool = True,
        action_record: ActionRecord | None = None,
    ) -> ActionRecord:
        if validate_action and action not in self.playable_actions:
            raise ValueError(f"Illegal action: {action}")

        s = self.state
        ps = s.player_state
        p = s.color_to_index[action.color]
        kind, val = action.action_type, action.value
        result = None

        if kind == ActionType.BUILD_SETTLEMENT:
            self._do_build_settlement(p, action.color, val)
        elif kind == ActionType.BUILD_ROAD:
            self._do_build_road(p, action.color, _edge(*val))
        elif kind == ActionType.BUILD_CITY:
            self._do_build_city(p, action.color, val)
        elif kind == ActionType.ROLL:
            result = self._do_roll(p)
        elif kind == ActionType.DISCARD_RESOURCE:
            self._do_discard(p, val)
        elif kind == ActionType.MOVE_ROBBER:
            result = self._do_move_robber(p, val)
        elif kind == ActionType.BUY_DEVELOPMENT_CARD:
            result = self._do_buy_dev(p)
        elif kind == ActionType.PLAY_KNIGHT_CARD:
            self._do_play_knight(p)
        elif kind == ActionType.PLAY_YEAR_OF_PLENTY:
            self._do_play_yop(p, val)
        elif kind == ActionType.PLAY_MONOPOLY:
            self._do_play_monopoly(p, val)
        elif kind == ActionType.PLAY_ROAD_BUILDING:
            self._do_play_road_building(p)
        elif kind == ActionType.MARITIME_TRADE:
            self._do_maritime_trade(p, val)
        elif kind == ActionType.CONFIRM_TRADE:
            self._do_confirm_trade(p, val)
        elif kind == ActionType.END_TURN:
            self._do_end_turn(p)
        else:
            raise ValueError(f"Unsupported action type: {kind}")

        record = action_record if action_record is not None else ActionRecord(action, result)
        s.action_records.append(record)
        self.playable_actions = [] if self.winning_color() is not None else self._generate_playable_actions()
        return record

    # ---- 個別アクション処理
    def _pay(self, p: int, cost: tuple[int, ...]) -> None:
        ps = self.state.player_state
        bank = self.state.resource_freqdeck
        for i, c in enumerate(cost):
            if c:
                ps[f"P{p}_{RESOURCES[i]}_IN_HAND"] -= c
                bank[i] += c

    def _add_vp(self, p: int, delta: int, public: bool = True) -> None:
        ps = self.state.player_state
        if public:
            ps[f"P{p}_VICTORY_POINTS"] += delta
        ps[f"P{p}_ACTUAL_VICTORY_POINTS"] += delta

    def _update_longest_road(self) -> None:
        s = self.state
        board = s.board
        ps = s.player_state
        before = board.road_color
        lengths = {
            c: compute_longest_road(s.buildings_by_color[c][ROAD], board.buildings, c)
            for c in s.colors
        }
        best = max(lengths.values())
        tops = [c for c, k in lengths.items() if k == best]
        if best < 5:
            holder = None
        elif before in tops:
            holder = before
        else:
            holder = tops[0] if len(tops) == 1 else None

        board.road_color = holder
        board.road_length = best if best >= 5 else 0
        for i, color in enumerate(s.colors):
            board.road_lengths[color] = lengths[color]
            ps[f"P{i}_LONGEST_ROAD_LENGTH"] = lengths[color]
            has = ps[f"P{i}_HAS_ROAD"]
            should = color == holder
            if has != should:
                ps[f"P{i}_HAS_ROAD"] = should
                self._add_vp(i, 2 if should else -2, public=True)

    def _do_build_settlement(self, p: int, color: Color, node: int) -> None:
        s = self.state
        ps = s.player_state
        if not s.is_initial_build_phase:
            self._pay(p, COSTS[SETTLEMENT])
        s.board.buildings[node] = (color, SETTLEMENT)
        s.buildings_by_color[color][SETTLEMENT].append(node)
        ps[f"P{p}_SETTLEMENTS_AVAILABLE"] -= 1
        self._add_vp(p, 1, public=True)

        if s.is_initial_build_phase:
            s._last_initial_settlement = node
            # 2軒目の開拓地は隣接タイルから初期資源を受け取る
            if s._setup_step >= len(s.players):
                for tile in s.board.map.land_tiles.values():
                    if tile.resource is not None and node in tile.nodes.values():
                        r_idx = RESOURCE_INDEX[tile.resource]
                        if s.resource_freqdeck[r_idx] > 0:
                            s.resource_freqdeck[r_idx] -= 1
                            ps[f"P{p}_{tile.resource}_IN_HAND"] += 1
            s.current_prompt = ActionPrompt.BUILD_INITIAL_ROAD
        else:
            self._update_longest_road()

    def _do_build_road(self, p: int, color: Color, edge: tuple[int, int]) -> None:
        s = self.state
        ps = s.player_state
        if s.is_initial_build_phase:
            pass
        elif s.is_road_building and s.free_roads_available > 0:
            s.free_roads_available -= 1
        else:
            self._pay(p, COSTS[ROAD])

        s.board.roads[edge] = color
        s.buildings_by_color[color][ROAD].append(edge)
        ps[f"P{p}_ROADS_AVAILABLE"] -= 1
        self._update_longest_road()

        if s.is_initial_build_phase:
            s._setup_step += 1
            s._last_initial_settlement = None
            if s._setup_step == len(s._setup_order):
                s.is_initial_build_phase = False
                s.current_turn_index = 0
                s.current_player_index = 0
                s.current_prompt = ActionPrompt.PLAY_TURN
            else:
                nxt = s._setup_order[s._setup_step]
                s.current_turn_index = nxt
                s.current_player_index = nxt
                s.current_prompt = ActionPrompt.BUILD_INITIAL_SETTLEMENT
        elif s.is_road_building:
            if s.free_roads_available <= 0 or ps[f"P{p}_ROADS_AVAILABLE"] <= 0 or not self._open_edges(p):
                s.is_road_building = False
                s.free_roads_available = 0

    def _do_build_city(self, p: int, color: Color, node: int) -> None:
        s = self.state
        ps = s.player_state
        self._pay(p, COSTS[CITY])
        s.board.buildings[node] = (color, CITY)
        s.buildings_by_color[color][SETTLEMENT].remove(node)
        s.buildings_by_color[color][CITY].append(node)
        ps[f"P{p}_SETTLEMENTS_AVAILABLE"] += 1
        ps[f"P{p}_CITIES_AVAILABLE"] -= 1
        self._add_vp(p, 1, public=True)

    def _do_roll(self, p: int) -> tuple[int, int]:
        s = self.state
        ps = s.player_state
        d1, d2 = self.rng.randint(1, 6), self.rng.randint(1, 6)
        total = d1 + d2
        ps[f"P{p}_HAS_ROLLED"] = True

        if total == 7:
            s.discard_counts = [0] * len(s.players)
            for i in range(len(s.players)):
                hand_size = sum(ps[f"P{i}_{r}_IN_HAND"] for r in RESOURCES)
                if hand_size > self.discard_limit:
                    s.discard_counts[i] = hand_size // 2
            first_discarder = self._next_discarder()
            if first_discarder is not None:
                s.current_player_index = first_discarder
                s.current_prompt = ActionPrompt.DISCARD
            else:
                s.current_prompt = ActionPrompt.MOVE_ROBBER
        else:
            board = s.board
            owed: dict[str, dict[int, int]] = {}
            for coord, tile in board.map.land_tiles.items():
                if tile.number != total or tile.resource is None or coord == board.robber_coordinate:
                    continue
                for node in tile.nodes.values():
                    if node in board.buildings:
                        b_color, b_kind = board.buildings[node]
                        idx = s.color_to_index[b_color]
                        k = 2 if b_kind == CITY else 1
                        res_owed = owed.setdefault(tile.resource, {})
                        res_owed[idx] = res_owed.get(idx, 0) + k
            for res, per_player in owed.items():
                r_idx = RESOURCE_INDEX[res]
                needed = sum(per_player.values())
                if needed <= s.resource_freqdeck[r_idx]:
                    s.resource_freqdeck[r_idx] -= needed
                    for idx, amt in per_player.items():
                        ps[f"P{idx}_{res}_IN_HAND"] += amt
                elif len(per_player) == 1 and s.resource_freqdeck[r_idx] > 0:
                    # 公式ルール: 対象者が1人だけなら銀行の残りをすべて渡す
                    idx = next(iter(per_player))
                    amt = s.resource_freqdeck[r_idx]
                    s.resource_freqdeck[r_idx] = 0
                    ps[f"P{idx}_{res}_IN_HAND"] += amt
        return (d1, d2)

    def _next_discarder(self) -> int | None:
        s = self.state
        n = len(s.players)
        for offset in range(n):
            idx = (s.current_turn_index + offset) % n
            if s.discard_counts[idx] > 0:
                return idx
        return None

    def _do_discard(self, p: int, res: str) -> None:
        s = self.state
        ps = s.player_state
        ps[f"P{p}_{res}_IN_HAND"] -= 1
        s.resource_freqdeck[RESOURCE_INDEX[res]] += 1
        s.discard_counts[p] -= 1
        if s.discard_counts[p] == 0:
            nxt = self._next_discarder()
            if nxt is not None:
                s.current_player_index = nxt
            else:
                s.current_player_index = s.current_turn_index
                s.current_prompt = ActionPrompt.MOVE_ROBBER

    def _do_move_robber(self, p: int, val: tuple[tuple[int, int, int], Color | None]) -> str | None:
        s = self.state
        ps = s.player_state
        coord, victim_color = val
        s.board.robber_coordinate = coord
        stolen = None
        if victim_color is not None:
            v_idx = s.color_to_index[victim_color]
            cards = [r for r in RESOURCES for _ in range(ps[f"P{v_idx}_{r}_IN_HAND"])]
            if cards:
                stolen = self.rng.choice(cards)
                ps[f"P{v_idx}_{stolen}_IN_HAND"] -= 1
                ps[f"P{p}_{stolen}_IN_HAND"] += 1
        s.current_prompt = ActionPrompt.PLAY_TURN
        return stolen

    def _do_buy_dev(self, p: int) -> str:
        s = self.state
        ps = s.player_state
        self._pay(p, COSTS["DEV"])
        card = s.development_listdeck.pop()
        ps[f"P{p}_{card}_IN_HAND"] += 1
        s._bought_this_turn[card] += 1
        if card == "VICTORY_POINT":
            self._add_vp(p, 1, public=False)
        return card

    def _do_play_knight(self, p: int) -> None:
        s = self.state
        ps = s.player_state
        ps[f"P{p}_KNIGHT_IN_HAND"] -= 1
        ps[f"P{p}_PLAYED_KNIGHT"] += 1
        if self.dev_limit is not None:
            ps[f"P{p}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"] = True
        k = ps[f"P{p}_PLAYED_KNIGHT"]
        h = s._army_holder
        if k >= 3 and h != p and (h is None or k > ps[f"P{h}_PLAYED_KNIGHT"]):
            if h is not None:
                ps[f"P{h}_HAS_ARMY"] = False
                self._add_vp(h, -2, public=True)
            ps[f"P{p}_HAS_ARMY"] = True
            self._add_vp(p, 2, public=True)
            s._army_holder = p
        s.current_prompt = ActionPrompt.MOVE_ROBBER

    def _do_play_yop(self, p: int, val: tuple[str, ...]) -> None:
        s = self.state
        ps = s.player_state
        ps[f"P{p}_YEAR_OF_PLENTY_IN_HAND"] -= 1
        ps[f"P{p}_PLAYED_YEAR_OF_PLENTY"] += 1
        if self.dev_limit == "all":
            ps[f"P{p}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"] = True
        for r in val:
            r_idx = RESOURCE_INDEX[r]
            if s.resource_freqdeck[r_idx] > 0:
                s.resource_freqdeck[r_idx] -= 1
                ps[f"P{p}_{r}_IN_HAND"] += 1

    def _do_play_monopoly(self, p: int, res: str) -> None:
        s = self.state
        ps = s.player_state
        ps[f"P{p}_MONOPOLY_IN_HAND"] -= 1
        ps[f"P{p}_PLAYED_MONOPOLY"] += 1
        if self.dev_limit == "all":
            ps[f"P{p}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"] = True
        total = 0
        for i in range(len(s.players)):
            if i != p:
                amt = ps[f"P{i}_{res}_IN_HAND"]
                if amt:
                    ps[f"P{i}_{res}_IN_HAND"] = 0
                    total += amt
        ps[f"P{p}_{res}_IN_HAND"] += total

    def _do_play_road_building(self, p: int) -> None:
        s = self.state
        ps = s.player_state
        ps[f"P{p}_ROAD_BUILDING_IN_HAND"] -= 1
        ps[f"P{p}_PLAYED_ROAD_BUILDING"] += 1
        if self.dev_limit == "all":
            ps[f"P{p}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"] = True
        avail = min(2, ps[f"P{p}_ROADS_AVAILABLE"])
        if avail > 0 and self._open_edges(p):
            s.is_road_building = True
            s.free_roads_available = avail

    def _do_maritime_trade(self, p: int, val: tuple) -> None:
        s = self.state
        ps = s.player_state
        give_cards = [r for r in val[:4] if r is not None]
        get_res = val[4]
        give_res = give_cards[0]
        rate = len(give_cards)
        ps[f"P{p}_{give_res}_IN_HAND"] -= rate
        s.resource_freqdeck[RESOURCE_INDEX[give_res]] += rate
        s.resource_freqdeck[RESOURCE_INDEX[get_res]] -= 1
        ps[f"P{p}_{get_res}_IN_HAND"] += 1

    def _do_confirm_trade(self, p: int, val: tuple) -> None:
        s = self.state
        ps = s.player_state
        give = val[:5]
        get = val[5:10]
        other = s.color_to_index[val[10]]
        for i, r in enumerate(RESOURCES):
            if give[i]:
                ps[f"P{p}_{r}_IN_HAND"] -= give[i]
                ps[f"P{other}_{r}_IN_HAND"] += give[i]
            if get[i]:
                ps[f"P{other}_{r}_IN_HAND"] -= get[i]
                ps[f"P{p}_{r}_IN_HAND"] += get[i]

    def _do_end_turn(self, p: int) -> None:
        s = self.state
        ps = s.player_state
        ps[f"P{p}_HAS_ROLLED"] = False
        ps[f"P{p}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"] = False
        s._bought_this_turn.clear()
        s.is_road_building = False
        s.free_roads_available = 0
        nxt = (s.current_turn_index + 1) % len(s.players)
        s.current_turn_index = nxt
        s.current_player_index = nxt
        s.current_prompt = ActionPrompt.PLAY_TURN

    # ---- 合法手生成
    def _can_settle_node(self, node: int) -> bool:
        buildings = self.state.board.buildings
        if node in buildings:
            return False
        for nbr in STATIC_GRAPH.neighbors(node):
            if nbr in buildings:
                return False
        return True

    def _network_nodes(self, p: int) -> set[int]:
        s = self.state
        color = s.colors[p]
        b = s.buildings_by_color[color]
        nodes: set[int] = set(b[SETTLEMENT]) | set(b[CITY])
        for e in b[ROAD]:
            nodes.update(e)
        buildings = s.board.buildings
        return {n for n in nodes if n not in buildings or buildings[n][0] == color}

    def _open_edges(self, p: int) -> list[tuple[int, int]]:
        roads = self.state.board.roads
        out: set[tuple[int, int]] = set()
        for a in self._network_nodes(p):
            for b in STATIC_GRAPH.neighbors(a):
                e = _edge(a, b)
                if e not in roads:
                    out.add(e)
        return sorted(out)

    def _trade_rates(self, p: int) -> list[int]:
        s = self.state
        color = s.colors[p]
        b = s.buildings_by_color[color]
        owned = set(b[SETTLEMENT]) | set(b[CITY])
        rates = [4] * 5
        port_nodes = s.board.map.port_nodes
        if owned & port_nodes.get(None, set()):
            rates = [3] * 5
        for i, r in enumerate(RESOURCES):
            if owned & port_nodes.get(r, set()):
                rates[i] = 2
        return rates

    def _can_afford(self, p: int, cost: tuple[int, ...]) -> bool:
        ps = self.state.player_state
        return all(ps[f"P{p}_{RESOURCES[i]}_IN_HAND"] >= c for i, c in enumerate(cost))

    def _generate_playable_actions(self) -> list[Action]:
        s = self.state
        ps = s.player_state
        p = s.current_player_index
        color = s.colors[p]
        prompt = s.current_prompt
        actions: list[Action] = []

        if prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT:
            for n in STATIC_GRAPH.nodes:
                if self._can_settle_node(n):
                    actions.append(Action(color, ActionType.BUILD_SETTLEMENT, n))
            return actions

        if prompt == ActionPrompt.BUILD_INITIAL_ROAD:
            node = s._last_initial_settlement
            for nbr in STATIC_GRAPH.neighbors(node):
                e = _edge(node, nbr)
                if e not in s.board.roads:
                    actions.append(Action(color, ActionType.BUILD_ROAD, e))
            return actions

        if prompt == ActionPrompt.DISCARD:
            for r in RESOURCES:
                if ps[f"P{p}_{r}_IN_HAND"] > 0:
                    actions.append(Action(color, ActionType.DISCARD_RESOURCE, r))
            return actions

        if prompt == ActionPrompt.MOVE_ROBBER:
            board = s.board
            for coord, tile in board.map.land_tiles.items():
                if coord == board.robber_coordinate:
                    continue
                victims = set()
                for node in tile.nodes.values():
                    if node in board.buildings:
                        b_color, _ = board.buildings[node]
                        if b_color != color:
                            v_idx = s.color_to_index[b_color]
                            if self.friendly_robber and ps[f"P{v_idx}_VICTORY_POINTS"] <= 2:
                                continue
                            if any(ps[f"P{v_idx}_{r}_IN_HAND"] > 0 for r in RESOURCES):
                                victims.add(b_color)
                if victims:
                    for vc in sorted(victims, key=lambda c: s.color_to_index[c]):
                        actions.append(Action(color, ActionType.MOVE_ROBBER, (coord, vc)))
                else:
                    actions.append(Action(color, ActionType.MOVE_ROBBER, (coord, None)))
            return actions

        # PLAY_TURN
        if s.is_road_building and s.free_roads_available > 0:
            for e in self._open_edges(p):
                actions.append(Action(color, ActionType.BUILD_ROAD, e))
            return actions

        has_rolled = ps[f"P{p}_HAS_ROLLED"]
        if not has_rolled:
            actions.append(Action(color, ActionType.ROLL, None))
            if not self.early_dev:
                return actions

        # 発展カードの使用（early_dev ならサイコロ前でも使用可能）
        played = ps[f"P{p}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"]
        if (self.dev_limit is None or not played) and ps[f"P{p}_KNIGHT_IN_HAND"] > s._bought_this_turn["KNIGHT"]:
            actions.append(Action(color, ActionType.PLAY_KNIGHT_CARD, None))
        if self.dev_limit != "all" or not played:
            if ps[f"P{p}_ROAD_BUILDING_IN_HAND"] > s._bought_this_turn["ROAD_BUILDING"]:
                if ps[f"P{p}_ROADS_AVAILABLE"] > 0 and self._open_edges(p):
                    actions.append(Action(color, ActionType.PLAY_ROAD_BUILDING, None))
            if ps[f"P{p}_YEAR_OF_PLENTY_IN_HAND"] > s._bought_this_turn["YEAR_OF_PLENTY"]:
                bank = s.resource_freqdeck
                avail_total = sum(bank)
                if avail_total >= 2:
                    for i in range(5):
                        for j in range(i, 5):
                            if (i == j and bank[i] >= 2) or (i != j and bank[i] >= 1 and bank[j] >= 1):
                                actions.append(
                                    Action(color, ActionType.PLAY_YEAR_OF_PLENTY, (RESOURCES[i], RESOURCES[j]))
                                )
                elif avail_total == 1:
                    r = RESOURCES[next(i for i in range(5) if bank[i] > 0)]
                    actions.append(Action(color, ActionType.PLAY_YEAR_OF_PLENTY, (r,)))
            if ps[f"P{p}_MONOPOLY_IN_HAND"] > s._bought_this_turn["MONOPOLY"]:
                for r in RESOURCES:
                    actions.append(Action(color, ActionType.PLAY_MONOPOLY, r))

        if not has_rolled:
            return actions

        # サイコロ後の建設・購入・銀行/港交換・ターン終了
        b = s.buildings_by_color[color]
        if ps[f"P{p}_CITIES_AVAILABLE"] > 0 and self._can_afford(p, COSTS[CITY]):
            for node in b[SETTLEMENT]:
                actions.append(Action(color, ActionType.BUILD_CITY, node))

        if ps[f"P{p}_SETTLEMENTS_AVAILABLE"] > 0 and self._can_afford(p, COSTS[SETTLEMENT]):
            for node in sorted(self._network_nodes(p)):
                if self._can_settle_node(node):
                    actions.append(Action(color, ActionType.BUILD_SETTLEMENT, node))

        if ps[f"P{p}_ROADS_AVAILABLE"] > 0 and self._can_afford(p, COSTS[ROAD]):
            for e in self._open_edges(p):
                actions.append(Action(color, ActionType.BUILD_ROAD, e))

        if s.development_listdeck and self._can_afford(p, COSTS["DEV"]):
            actions.append(Action(color, ActionType.BUY_DEVELOPMENT_CARD, None))

        rates = self._trade_rates(p)
        for i, give_res in enumerate(RESOURCES):
            rate = rates[i]
            if ps[f"P{p}_{give_res}_IN_HAND"] >= rate:
                prefix = [give_res] * rate + [None] * (4 - rate)
                for j, get_res in enumerate(RESOURCES):
                    if j != i and s.resource_freqdeck[j] > 0:
                        actions.append(
                            Action(color, ActionType.MARITIME_TRADE, tuple(prefix + [get_res]))
                        )

        actions.append(Action(color, ActionType.END_TURN, None))
        return actions
