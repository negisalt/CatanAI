"""騎士を1ターンに何度でも使える対局（標準は1回だけ）のテスト"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "catan")]

import catan_log
from catan_engine import RESOURCES, ActionPrompt, ActionType
from catan_table import Table
from play_catan import Room

# テストの対局を logs フォルダに混ぜない
catan_log.LOG_DIR = Path(tempfile.mkdtemp())
KNIGHT, MONOPOLY = ActionType.PLAY_KNIGHT_CARD, ActionType.PLAY_MONOPOLY
SEATS = [{"name": f"P{i}", "ai": True} for i in range(3)]


class TestFreeKnights(unittest.TestCase):
    def table(self, rolled=True, **options):
        """席0の番で、騎士4枚と独占2枚を持っているところ"""
        t = Table(SEATS, seed=5, keep_log=False, nego=False, **options)
        while t.state.is_initial_build_phase:
            t.ai_step()
        self.ps = t.state.player_state
        self.ps.update({"P0_KNIGHT_IN_HAND": 4, "P0_MONOPOLY_IN_HAND": 2, "P0_HAS_ROLLED": rolled})
        t.game.playable_actions = t.game._generate_playable_actions()
        return t

    def kinds(self, t):
        return {a.action_type for a in t.game.playable_actions}

    def play(self, t, kind):
        t.play(next(a for a in t.game.playable_actions if a.action_type == kind))

    def knight(self, t):
        self.play(t, KNIGHT)
        if t.winner is None:
            self.assertEqual(t.state.current_prompt, ActionPrompt.MOVE_ROBBER)
            self.assertEqual(self.kinds(t), {ActionType.MOVE_ROBBER})  # 盗賊を動かすまで、次の騎士は使えない
            self.play(t, ActionType.MOVE_ROBBER)

    def test_standard_is_one_card_per_turn(self):
        t = self.table()
        self.knight(t)
        self.assertFalse({KNIGHT, MONOPOLY} & self.kinds(t))

    def test_many_knights_and_one_other_card(self):
        t = self.table(free_knights=True)
        self.knight(t)
        self.knight(t)
        self.assertLessEqual({KNIGHT, MONOPOLY}, self.kinds(t))
        self.play(t, MONOPOLY)  # 騎士のあとでも、ほかのカードを1枚使える
        self.assertNotIn(MONOPOLY, self.kinds(t))
        self.knight(t)  # ほかのカードのあとでも、騎士を使える
        self.assertEqual(self.ps["P0_PLAYED_KNIGHT"], 3)
        self.assertTrue(self.ps["P0_HAS_ARMY"])

    def test_knights_bought_this_turn_are_not_usable(self):
        t = self.table(free_knights=True)
        t.state._bought_this_turn["KNIGHT"] = 3  # 4枚のうち3枚は、この番に買った
        t.game.playable_actions = t.game._generate_playable_actions()
        self.knight(t)
        self.assertEqual(self.ps["P0_KNIGHT_IN_HAND"], 3)
        self.assertNotIn(KNIGHT, self.kinds(t))

    def test_before_the_roll_follows_the_other_setting(self):
        for early in (False, True):
            for free in (False, True):
                t = self.table(rolled=False, early_dev=early, free_knights=free)
                self.assertEqual(KNIGHT in self.kinds(t), early)
                if early:
                    self.knight(t)
                    self.assertEqual(KNIGHT in self.kinds(t), free)
                    self.assertFalse(self.ps["P0_HAS_ROLLED"])

    def test_army_can_win_in_the_middle_of_a_turn(self):
        t = self.table(free_knights=True)
        self.ps.update({"P0_ACTUAL_VICTORY_POINTS": 8, "P0_VICTORY_POINTS": 8})
        for _ in range(3):
            self.assertIsNone(t.winner)
            self.knight(t)
        self.assertEqual(t.winner, 0)

    def test_ai_plans_a_row_of_knights(self):
        """3枚続けて使えば最大騎士力で勝てるとき、AIは続けて使う。1回だけの対局では1枚で止まる"""
        for free, count in ((True, 3), (False, 1)):
            t = self.table(free_knights=free)
            self.ps.update({"P0_ACTUAL_VICTORY_POINTS": 8, "P0_VICTORY_POINTS": 8})
            for r in RESOURCES:
                self.ps[f"P0_{r}_IN_HAND"] = 0
            t.game.playable_actions = t.game._generate_playable_actions()
            while t.winner is None and t.turn == 0:
                t.ai_step()
            self.assertEqual(self.ps["P0_PLAYED_KNIGHT"], count)
            self.assertEqual(t.winner, 0 if free else None)

    def test_room_setting(self):
        room = Room()
        with room.lock:
            for options, want in (({}, False), ({"freeKnights": True}, True), ({"freeKnights": None}, False)):
                room.new({"seats": ["ai"] * 3, **options})
                self.assertIs(room.view(None, False)["freeKnights"], want)
                self.assertIs(room.table.game.free_knights, want)
                self.assertIs(room.table.log.data["freeKnights"], want)
            for bad in ("many", 1, []):
                with self.assertRaises(ValueError):
                    room.new({"seats": ["ai"] * 3, "freeKnights": bad})


if __name__ == "__main__":
    unittest.main(verbosity=2)
