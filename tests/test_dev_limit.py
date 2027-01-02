"""1ターンに使える発展カードの枚数（騎士は1回だけか何度でも、ほかは何度でも）のテスト"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "catan")]

import catan_log
from catan_engine import RESOURCES, ActionPrompt, ActionType, Color, Game, Player
from catan_table import Table
from play_catan import Room

# テストの対局を logs フォルダに混ぜない
catan_log.LOG_DIR = Path(tempfile.mkdtemp())
KNIGHT, MONOPOLY = ActionType.PLAY_KNIGHT_CARD, ActionType.PLAY_MONOPOLY
PLENTY, ROADS = ActionType.PLAY_YEAR_OF_PLENTY, ActionType.PLAY_ROAD_BUILDING
SEATS = [{"name": f"P{i}", "ai": True} for i in range(3)]


class TestDevLimit(unittest.TestCase):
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

    def test_one_knight_and_any_number_of_others(self):
        t = self.table()
        self.play(t, MONOPOLY)
        self.knight(t)  # ほかのカードのあとでも、騎士を1枚使える
        self.assertNotIn(KNIGHT, self.kinds(t))
        self.play(t, MONOPOLY)
        self.assertEqual(self.ps["P0_PLAYED_MONOPOLY"], 2)
        self.assertNotIn(MONOPOLY, self.kinds(t))  # 手札にもうない

    def test_many_knights_mixed_with_others(self):
        t = self.table(free_knights=True)
        for kind in (KNIGHT, MONOPOLY, KNIGHT, KNIGHT, MONOPOLY, KNIGHT):
            self.knight(t) if kind == KNIGHT else self.play(t, kind)
        self.assertEqual((self.ps["P0_PLAYED_KNIGHT"], self.ps["P0_PLAYED_MONOPOLY"]), (4, 2))
        self.assertTrue(self.ps["P0_HAS_ARMY"])

    def test_road_building_twice_finishes_roads_first(self):
        t = self.table()
        self.ps["P0_ROAD_BUILDING_IN_HAND"] = 2
        t.game.playable_actions = t.game._generate_playable_actions()
        before = self.ps["P0_ROADS_AVAILABLE"]
        for _ in range(2):
            self.play(t, ROADS)
            for _ in range(2):
                self.assertEqual(self.kinds(t), {ActionType.BUILD_ROAD})
                self.play(t, ActionType.BUILD_ROAD)
        self.assertEqual(self.ps["P0_ROADS_AVAILABLE"], before - 4)

    def test_plenty_until_the_bank_is_empty(self):
        t = self.table()
        self.ps["P0_YEAR_OF_PLENTY_IN_HAND"] = 3
        t.state.resource_freqdeck[:] = [2, 0, 1, 0, 0]
        t.game.playable_actions = t.game._generate_playable_actions()
        self.play(t, PLENTY)
        self.play(t, PLENTY)  # 残りの1枚だけをもらう
        self.assertEqual(sum(t.state.resource_freqdeck), 0)
        self.assertNotIn(PLENTY, self.kinds(t))

    def test_others_bought_this_turn_are_not_usable(self):
        t = self.table()
        t.state._bought_this_turn["MONOPOLY"] = 1
        t.game.playable_actions = t.game._generate_playable_actions()
        self.play(t, MONOPOLY)
        self.assertEqual(self.ps["P0_MONOPOLY_IN_HAND"], 1)
        self.assertNotIn(MONOPOLY, self.kinds(t))

    def test_engine_alone_keeps_the_official_rule(self):
        t = self.table()
        t.game.dev_limit = Game([Player(c) for c in list(Color)[:3]], seed=1).dev_limit
        self.assertEqual(t.game.dev_limit, "all")
        self.play(t, MONOPOLY)
        self.assertFalse({KNIGHT, MONOPOLY} & self.kinds(t))

    def test_ai_uses_two_plenties_to_win(self):
        """発見2枚で都市の材料がそろって勝てるとき、AIは続けて使う"""
        t = self.table()
        for d in ("KNIGHT", "MONOPOLY"):
            self.ps[f"P0_{d}_IN_HAND"] = 0
        self.ps.update({"P0_YEAR_OF_PLENTY_IN_HAND": 2, "P0_ACTUAL_VICTORY_POINTS": 9, "P0_VICTORY_POINTS": 9})
        for r, k in zip(RESOURCES, (0, 0, 0, 1, 0)):
            self.ps[f"P0_{r}_IN_HAND"] = k
        t.game.playable_actions = t.game._generate_playable_actions()
        while t.winner is None and t.turn == 0:
            t.ai_step()
        self.assertEqual(t.winner, 0)
        self.assertEqual(self.ps["P0_PLAYED_YEAR_OF_PLENTY"], 2)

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
                self.assertEqual(MONOPOLY in self.kinds(t), early)
                if early:
                    self.knight(t)
                    self.assertEqual(KNIGHT in self.kinds(t), free)
                    self.play(t, MONOPOLY)
                    self.assertIn(MONOPOLY, self.kinds(t))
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
                self.assertEqual(room.table.game.dev_limit, None if want else "knight")
                self.assertIs(room.table.log.data["freeKnights"], want)
            for bad in ("many", 1, []):
                with self.assertRaises(ValueError):
                    room.new({"seats": ["ai"] * 3, "freeKnights": bad})


if __name__ == "__main__":
    unittest.main(verbosity=2)
