"""catan_engine.py と既存モジュール一式の統合テスト"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "catan")]

import catan_engine as ce
import catan_log
from catan_log import GameLog, Geometry
from catan_table import FRAME, Table, custom_map
from mybot import NegiBot
from negibot2 import NegiBot2
from negotiator import NegiTrader
from play_catan import Room, moves

# テストの対局を logs フォルダに混ぜない
catan_log.LOG_DIR = Path(tempfile.mkdtemp())


class TestCatanEngine(unittest.TestCase):
    def test_no_catanatron_imported(self):
        self.assertNotIn("catanatron", sys.modules)

    def test_board_topology_and_geometry(self):
        cmap = ce.build_map("BASE")
        self.assertEqual(len(cmap.land_tiles), 19)
        self.assertEqual(len(cmap.land_nodes), 54)
        self.assertEqual(len(cmap.ports_by_id), 9)

        # 72本の辺
        edges = {ce._edge(a, b) for a in ce.STATIC_GRAPH.nodes for b in ce.STATIC_GRAPH.neighbors(a)}
        self.assertEqual(len(edges), 72)

        # 9つの港は互いに重ならない18個の海岸頂点を持つ
        all_port_nodes = []
        for port in cmap.ports_by_id.values():
            refs = ce.PORT_DIRECTION_TO_NODEREFS[port.direction]
            all_port_nodes.extend(port.nodes[r] for r in refs)
        self.assertEqual(len(all_port_nodes), 18)
        self.assertEqual(len(set(all_port_nodes)), 18)

        geo = Geometry(cmap)
        self.assertEqual(len(geo.tiles), 19)
        self.assertEqual(len(geo.v), 54)
        self.assertEqual(len(geo.e), 72)
        self.assertEqual(len(geo.ports), 9)
        self.assertEqual(set(geo.ports.keys()), set(FRAME.ports.keys()))

    def test_random_map_no_adjacent_6_and_8(self):
        for seed in range(50):
            cmap = ce.build_map("BASE", rng=ce.random.Random(seed))
            for coord, tile in cmap.land_tiles.items():
                if tile.number in (6, 8):
                    for nbr in ce._LAND_ADJ[coord]:
                        self.assertNotIn(
                            cmap.land_tiles[nbr].number,
                            (6, 8),
                            f"Red numbers adjacent at seed={seed}: {coord} and {nbr}",
                        )

    def test_bank_shortage_official_rule(self):
        players = [ce.Player(c) for c in (ce.Color.RED, ce.Color.BLUE, ce.Color.ORANGE)]
        game = ce.Game(players, seed=5)
        s = game.state
        ps = s.player_state
        # 砂漠以外で数字が 4 のタイルを1つ見つける
        coord, tile = next((c, t) for c, t in s.board.map.land_tiles.items() if t.resource is not None)
        res = tile.resource
        r_idx = ce.RESOURCE_INDEX[res]
        nodes = list(tile.nodes.values())

        # ケース1: 対象が1人だけ（都市で2枚必要）だが銀行に1枚しかない -> 残り1枚をもらえる
        s.board.buildings.clear()
        s.board.buildings[nodes[0]] = (s.colors[0], ce.CITY)
        s.resource_freqdeck[r_idx] = 1
        ps[f"P0_{res}_IN_HAND"] = 0
        game.rng.randint = lambda a, b: tile.number // 2 if a == 1 else 0
        # 直接ダイス合計が tile.number になるように固定
        d1 = max(1, min(6, tile.number - 1))
        d2 = tile.number - d1
        rolls = iter([d1, d2])
        game.rng.randint = lambda a, b: next(rolls)
        game._do_roll(0)
        self.assertEqual(ps[f"P0_{res}_IN_HAND"], 1)
        self.assertEqual(s.resource_freqdeck[r_idx], 0)

        # ケース2: 対象が2人（各1枚で計2枚必要）だが銀行に1枚しかない -> 誰ももらえない
        s.board.buildings.clear()
        s.board.buildings[nodes[0]] = (s.colors[0], ce.SETTLEMENT)
        s.board.buildings[nodes[2]] = (s.colors[1], ce.SETTLEMENT)
        s.resource_freqdeck[r_idx] = 1
        ps[f"P0_{res}_IN_HAND"] = 0
        ps[f"P1_{res}_IN_HAND"] = 0
        rolls = iter([d1, d2])
        game.rng.randint = lambda a, b: next(rolls)
        game._do_roll(0)
        self.assertEqual(ps[f"P0_{res}_IN_HAND"], 0)
        self.assertEqual(ps[f"P1_{res}_IN_HAND"], 0)
        self.assertEqual(s.resource_freqdeck[r_idx], 1)

    def test_custom_map_roundtrip(self):
        cmap = ce.build_map("BASE")
        geo = Geometry(cmap)
        tiles_in = [[t["r"], t["n"]] for t in geo.board()]
        ports_in = {str(e): r for e, r in geo.ports.items()}

        rebuilt = custom_map(tiles_in, ports_in)
        geo2 = Geometry(rebuilt)
        self.assertEqual([[t["r"], t["n"]] for t in geo2.board()], tiles_in)
        self.assertEqual({str(e): r for e, r in geo2.ports.items()}, ports_in)

    def test_longest_road_splitting(self):
        players = [ce.Player(c) for c in (ce.Color.RED, ce.Color.BLUE, ce.Color.ORANGE)]
        game = ce.Game(players, seed=1)
        s = game.state
        red, blue = s.colors[0], s.colors[1]
        # 5本の一直線の道を作る（グラフ上の単純パスを探索）
        path = []
        cur = next(iter(ce.STATIC_GRAPH.nodes))
        path.append(cur)
        while len(path) < 6:
            nxt = next(n for n in ce.STATIC_GRAPH.neighbors(cur) if n not in path)
            path.append(nxt)
            cur = nxt
        for a, b in zip(path, path[1:]):
            e = ce._edge(a, b)
            s.board.roads[e] = red
            s.buildings_by_color[red][ce.ROAD].append(e)
        game._update_longest_road()
        self.assertEqual(s.board.road_color, red)
        self.assertEqual(s.player_state["P0_LONGEST_ROAD_LENGTH"], 5)
        self.assertTrue(s.player_state["P0_HAS_ROAD"])
        self.assertEqual(s.player_state["P0_VICTORY_POINTS"], 2)

        # 真ん中の頂点に相手の開拓地を置いて分断（長さ3と2に分かれる -> 5未満で剥奪）
        mid = path[3]
        s.board.buildings[mid] = (blue, ce.SETTLEMENT)
        s.buildings_by_color[blue][ce.SETTLEMENT].append(mid)
        game._update_longest_road()
        self.assertIsNone(s.board.road_color)
        self.assertEqual(s.player_state["P0_LONGEST_ROAD_LENGTH"], 3)
        self.assertFalse(s.player_state["P0_HAS_ROAD"])
        self.assertEqual(s.player_state["P0_VICTORY_POINTS"], 0)

    def test_dev_card_same_turn_restriction_and_vp(self):
        players = [ce.Player(c) for c in (ce.Color.RED, ce.Color.BLUE, ce.Color.ORANGE)]
        game = ce.Game(players, seed=2)
        s = game.state
        ps = s.player_state
        # 初期配置をスキップしてP0のサイコロ後状態にする
        s.is_initial_build_phase = False
        s.current_prompt = ce.ActionPrompt.PLAY_TURN
        s.current_turn_index = 0
        s.current_player_index = 0
        ps["P0_HAS_ROLLED"] = True
        ps["P0_SHEEP_IN_HAND"] = 2
        ps["P0_WHEAT_IN_HAND"] = 2
        ps["P0_ORE_IN_HAND"] = 2
        s.development_listdeck = ["VICTORY_POINT", "KNIGHT"]
        game.playable_actions = game._generate_playable_actions()

        # 騎士を購入 -> 同じターンには使えない
        rec1 = game.execute(ce.Action(s.colors[0], ce.ActionType.BUY_DEVELOPMENT_CARD, None))
        self.assertEqual(rec1.result, "KNIGHT")
        self.assertFalse(any(a.action_type == ce.ActionType.PLAY_KNIGHT_CARD for a in game.playable_actions))

        # 勝利点カードを購入 -> 公開VPは増えず、ACTUAL_VPだけ増える
        rec2 = game.execute(ce.Action(s.colors[0], ce.ActionType.BUY_DEVELOPMENT_CARD, None))
        self.assertEqual(rec2.result, "VICTORY_POINT")
        self.assertEqual(ps["P0_VICTORY_POINTS"], 0)
        self.assertEqual(ps["P0_ACTUAL_VICTORY_POINTS"], 1)

    def test_full_game_negibot2_vs_mybot(self):
        players = [
            NegiBot2(ce.Color.RED),
            NegiBot2(ce.Color.BLUE),
            NegiBot(ce.Color.ORANGE),
            NegiBot(ce.Color.WHITE),
        ]
        game = ce.Game(players, seed=42)
        steps = 0
        while game.winning_color() is None and steps < 4000:
            game.play_tick()
            steps += 1
        self.assertIsNotNone(game.winning_color(), f"Game did not finish in {steps} steps")
        self.assertLess(steps, 4000)

    def test_full_table_game_with_negotiation_4p_and_3p(self):
        for n in (4, 3):
            seats = [{"name": f"AI{i}", "ai": True} for i in range(n)]
            table = Table(seats, keep_log=False, seed=100 + n)
            steps = 0
            while table.winner is None and steps < 4000:
                kind = table.ai_step(act=True)
                self.assertIsNotNone(kind)
                steps += 1
            self.assertIsNotNone(table.winner, f"{n}P table game did not finish")

    def test_room_api_and_human_view(self):
        room = Room()
        with room.lock:
            res = room.new({"seats": ["human", "ai", "ai", "ai"], "name": "テスト太郎", "pace": "fast"})
            token = res["token"]
            self.assertIsNotNone(token)
            self.assertIsNotNone(room.table)
            log_path = room.table.log.path
            v = room.view(token, host=True)
            self.assertEqual(v["phase"], "setup")
            self.assertEqual(len(v["tiles"]), 19)
            self.assertEqual(len(v["players"]), 4)
            # 人間の手番までAIを進める
            for _ in range(30):
                if room.table.actor == room.seat_of(token):
                    break
                room.table.ai_step(act=True)
            me = room.seat_of(token)
            self.assertEqual(room.table.actor, me)
            legal = moves(room.table)
            self.assertTrue(any(k.startswith("settle:") for k in legal))
            first_key = next(k for k in legal if k.startswith("settle:"))
            room.act(me, {"do": "move", "key": first_key})
            # 次は道配置
            legal2 = moves(room.table)
            self.assertTrue(any(k.startswith("road:") for k in legal2))
            self.assertNotIn("catanatron", sys.modules)
        if log_path.exists():
            log_path.unlink()


    def two_humans(self, **options):
        room = Room()
        room.lock.acquire()
        self.addCleanup(room.lock.release)
        host = room.new({"seats": ["human", "human", "ai"], "name": "A", **options})["token"]
        guest = room.join({"name": "B"})["token"]
        for _ in range(400):  # 最初の配置を終えて、手札がある所まで進める
            if not room.table.state.is_initial_build_phase:
                break
            if not room.table.ai_step():
                room.table.play(room.table.game.playable_actions[0])
            room.changed()
        return room, host, guest

    def test_hands_are_hidden_unless_open(self):
        for is_open in (False, True):
            room, host, guest = self.two_humans(open=is_open)
            views = room.p2p_views({"g": guest, "none": None})["views"]
            me = views["g"]["me"]
            for i, p in enumerate(views["g"]["players"]):
                self.assertEqual("hand" in p, is_open or i == me)
                self.assertEqual("dev" in p, i == me)
            self.assertEqual(any("hand" in p for p in views["none"]["players"]), is_open)

    def test_p2p_views_never_act_as_host(self):
        room, host, guest = self.two_humans()
        view = room.p2p_views({"x": host})["views"]["x"]
        self.assertIsNone(view["me"])
        self.assertFalse(view["host"])

    def test_no_negotiation_and_clock(self):
        room, host, guest = self.two_humans(nego=False)
        view = room.view(host, True)
        self.assertFalse(view["nego"])
        self.assertFalse(view["canTrade"])
        self.assertEqual(len(view["players"][0]["time"]), 2)
        self.assertTrue(all(not view["players"][i]["ai"] for i in view["clock"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
