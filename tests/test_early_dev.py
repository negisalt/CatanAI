"""サイコロを振る前の発展カード（標準は禁止、カスタマイズで許可）のテスト"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "catan")]

import catan_log
from catan_engine import ActionPrompt, ActionType
from catan_table import Table
from play_catan import Room

# テストの対局を logs フォルダに混ぜない
catan_log.LOG_DIR = Path(tempfile.mkdtemp())
DEVS = ("KNIGHT", "YEAR_OF_PLENTY", "MONOPOLY", "ROAD_BUILDING")
PLAYS = {
    ActionType.PLAY_KNIGHT_CARD, ActionType.PLAY_YEAR_OF_PLENTY, ActionType.PLAY_MONOPOLY, ActionType.PLAY_ROAD_BUILDING,
}  # fmt: skip
KEYS = {"knight", "yop", "mono", "roadbuild"}


class TestEarlyDev(unittest.TestCase):
    def room(self, **options):
        """人（席 me）の、サイコロを振る前で、4種類の発展カードを1枚ずつ持っているところ"""
        room = Room()
        room.lock.acquire()
        self.addCleanup(room.lock.release)
        room.new({"seats": ["human", "ai", "ai"], "name": "A", **options})
        t = room.table
        me = next(i for i, s in enumerate(t.seats) if not s["ai"])
        while t.state.is_initial_build_phase or t.turn != me:
            if t.is_ai(t.actor):
                if t.ai_step() is None:
                    for o in t.open_offers():
                        t.close(o, "withdrawn")
            else:
                t.play(t.game.playable_actions[0])
        self.assertEqual(t.state.current_prompt, ActionPrompt.PLAY_TURN)
        for d in DEVS:
            t.state.player_state[f"P{me}_{d}_IN_HAND"] = 1
        t.game.playable_actions = t.game._generate_playable_actions()
        return room, t, me

    def kinds(self, room, me):
        return {m.split(":")[0] for m in room.view(room.table.seats[me]["token"], False)["moves"]}

    def test_forbidden_by_default_even_when_sent_directly(self):
        for options in ({}, {"early": False}, {"early": None}):
            room, t, me = self.room(**options)
            self.assertIs(room.view(None, False)["early"], False)
            self.assertEqual(self.kinds(room, me), {"roll"})
            for key in ("knight", "roadbuild", "mono:0", "yop:0:1"):
                with self.assertRaises(ValueError):
                    room.act(me, {"do": "move", "key": key})
            self.assertEqual(t.state.player_state[f"P{me}_KNIGHT_IN_HAND"], 1)

    def test_usable_after_the_roll(self):
        room, t, me = self.room()
        t.game.rng.randint = lambda a, b: 2  # 7を避ける
        room.act(me, {"do": "move", "key": "roll"})
        self.assertLessEqual(KEYS, self.kinds(room, me))
        room.act(me, {"do": "move", "key": "knight"})
        self.assertEqual(t.state.current_prompt, ActionPrompt.MOVE_ROBBER)
        room.act(me, {"do": "move", "key": next(m for m in room.view(t.seats[me]["token"], False)["moves"])})
        self.assertEqual(KEYS & self.kinds(room, me), KEYS - {"knight"})  # 騎士は1ターンに1枚まで

    def test_allowed_when_customized(self):
        for key in ("knight", "roadbuild", "mono:0", "yop:0:1"):
            room, t, me = self.room(early=True)
            self.assertIs(room.view(None, False)["early"], True)
            self.assertEqual(self.kinds(room, me), KEYS | {"roll"})
            room.act(me, {"do": "move", "key": key})
            self.assertFalse(t.state.player_state[f"P{me}_HAS_ROLLED"])

    def test_next_game_goes_back_to_forbidden(self):
        room, _, _ = self.room(early=True)
        room.new({"seats": ["ai"] * 3})
        self.assertFalse(room.view(None, False)["early"])
        self.assertFalse(room.table.game.early_dev)

    def test_bad_value_is_refused(self):
        room = Room()
        with room.lock:
            for bad in ("on", 1, [], {}):
                with self.assertRaises(ValueError):
                    room.new({"seats": ["ai"] * 3, "early": bad})

    def test_log_says_which_rule_was_used(self):
        seats = [{"name": f"P{i}", "ai": True} for i in range(3)]
        self.assertIs(Table(seats, seed=1).log.data["earlyDev"], False)
        log = Table(seats, seed=1, early_dev=True).log
        self.assertIs(log.data["earlyDev"], True)
        self.assertIn("振る前の発展カードあり", log.data["name"])

    def early_plays(self, **options):
        """AIどうしの対局を最後まで進めて、発展カードを使った (振る前の回数, 振った後の回数)"""
        cards = {"dev": [30, 2, 2, 2, 0], "bank": [19] * 5}  # 騎士を多くして、使う場面を増やす
        t = Table([{"name": f"P{i}", "ai": True} for i in range(3)], seed=7, nego=False, cards=cards, **options)
        while t.winner is None and t.ai_step() is not None:
            pass
        self.assertIsNotNone(t.winner)
        counts, rolled = [0, 0], False
        for action, _ in t.state.action_records:
            if action.action_type == ActionType.ROLL:
                rolled = True
            elif action.action_type == ActionType.END_TURN:
                rolled = False
            elif action.action_type in PLAYS:
                counts[rolled] += 1
        return counts

    def test_ai_follows_the_rule(self):
        games = [self.early_plays() for _ in range(3)]
        self.assertEqual(sum(before for before, _ in games), 0)
        self.assertGreater(sum(after for _, after in games), 0)
        self.assertGreater(sum(self.early_plays(early_dev=True)[0] for _ in range(4)), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
