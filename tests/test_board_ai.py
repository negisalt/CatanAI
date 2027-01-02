"""決まった盤で学習したAIのテスト"""

import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "catan")]

import catan_log
from board_ai import EXTRA, FOLDER, BoardTrader, board_ai, learned_boards
from board_code import decode, encode
from catan_table import Table, custom_map
from negibot2 import PUBLIC_SIZE, SELF_SIZE
from negotiator import NegiTrader
from play_catan import Room
from rl.agents import LearnedAgent
from rl.catan_env import CatanEnv, random_board, start_agents

# テストの対局を logs フォルダに混ぜない
catan_log.LOG_DIR = Path(tempfile.mkdtemp())
CODE = learned_boards()[0]
TILES, PORTS = decode(CODE)
BOARD = {"tiles": TILES, "ports": PORTS}


def table(ai):
    """学習した盤で、初期配置まで進めた4人戦"""
    t = Table([{"name": str(i), "ai": True} for i in range(4)], keep_log=False, seed=1, catan_map=custom_map(TILES, PORTS), ai=ai)
    while t.state.is_initial_build_phase:
        t.ai_step()
    return t


class TestBoardAI(unittest.TestCase):
    def room(self, **body):
        room = Room()
        with room.lock:
            room.new({"seats": ["human", "ai", "ai", "ai"], "name": "A", "board": BOARD, "learned": True, **body})
        return room

    def test_files(self):
        for code in learned_boards():
            self.assertEqual(encode(*decode(code)), code)  # ファイルの名前が、そろえた書き方の盤コード
            clever = board_ai(code).clever
            self.assertEqual(len(clever.self_net.layers[0][0][0]), SELF_SIZE + EXTRA)
            self.assertEqual(len(clever.public_net.layers[0][0][0]), PUBLIC_SIZE + EXTRA)
            self.assertTrue((FOLDER / f"{code}.json").is_file())
        self.assertIsNone(board_ai(random_board(2)))
        self.assertIsNone(board_ai("../negibot2_weights"))

    def test_room_uses_the_learned_ai(self):
        room = self.room()
        view = room.view(None, True)
        self.assertTrue(view["learnedAi"])
        self.assertIn(CODE, view["learned"])
        t = room.table
        for i in range(4):
            self.assertEqual(isinstance(t.player(i), BoardTrader), t.is_ai(i))
        self.assertEqual(sorted(s["name"] for s in t.seats if s["ai"]), ["学習ボットA", "学習ボットB", "学習ボットC"])
        me = next(i for i in range(4) if not t.is_ai(i))
        with room.lock:
            room.replace(me)
        self.assertIsInstance(t.player(me), BoardTrader)

    def test_normal_ai_by_default(self):
        for learned in (None, False):
            room = self.room(learned=learned)
            self.assertFalse(room.view(None, True)["learnedAi"])
            self.assertFalse(any(isinstance(p, BoardTrader) for p in room.table.state.players))
        with room.lock:  # 学習したAIの対局のあとでも、次の対局には残らない
            room.new({"seats": ["ai"] * 3})
        self.assertFalse(any(isinstance(p, BoardTrader) for p in room.table.state.players))

    def test_refuses_other_games(self):
        tiles, ports = decode(random_board(2))
        for body in ({"board": {"tiles": tiles, "ports": ports}}, {"board": None}, {"seats": ["human", "ai", "ai"]}, {"learned": 1}):
            with self.assertRaises(ValueError, msg=str(body)):
                self.room(**body)
        with self.assertRaises(ValueError):
            env = CatanEnv(board=random_board(2))
            env.reset(0)
            start_agents(env, [LearnedAgent() for _ in range(4)])

    def test_places_like_the_normal_ai(self):
        a, b = table(board_ai(CODE)), table(NegiTrader)
        self.assertEqual(list(a.state.board.buildings), list(b.state.board.buildings))
        self.assertEqual(set(a.state.board.roads), set(b.state.board.roads))

    def test_value_after_moving_the_robber(self):
        """先読みの途中で覚えた点を使っても、最初から計算したときと同じになる"""
        t = table(board_ai(CODE))
        bot, rng = t.player(0), random.Random(0)
        for _ in range(30):
            v = bot.view(t.game)
            bot.clever(v)
            v.move_robber(rng.choice([c for c in v.m.tile_nodes if c != v.robber]), None)
            kept = bot.clever(v)
            v.cache = {}
            self.assertAlmostEqual(kept, bot.clever(v), places=12)

    def test_plays_a_game(self):
        t = Table([{"name": str(i), "ai": True} for i in range(4)], keep_log=False, seed=2, catan_map=custom_map(TILES, PORTS), nego=False, ai=board_ai(CODE))
        for _ in range(5000):
            if t.ai_step() is None:
                break
        self.assertIsNotNone(t.winner)


if __name__ == "__main__":
    unittest.main()
