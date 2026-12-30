"""対局ごとに変えられるカードの枚数のテスト"""

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "catan")]

import catan_log
from catan_engine import DEV_CARDS, RESOURCES
from catan_table import Table
from play_catan import CARD_RANGE, STANDARD_CARDS, Room, card_counts

# テストの対局を logs フォルダに混ぜない
catan_log.LOG_DIR = Path(tempfile.mkdtemp())
ODD = {"dev": [3, 0, 7, 1, 4], "bank": [10, 40, 19, 12, 25]}


class TestCardCounts(unittest.TestCase):
    def room(self, seats=("human", "human", "ai"), **options):
        room = Room()
        room.lock.acquire()
        self.addCleanup(room.lock.release)
        room.new({"seats": list(seats), "name": "A", **options})
        return room

    def test_counts_are_used_and_standard_comes_back(self):
        room = self.room(cards=ODD)
        self.assertEqual(room.view(None, False)["cards"], ODD)  # 始まる前から、参加する人にも見える
        room.join({"name": "B"})
        state = room.table.state
        self.assertEqual(state.resource_freqdeck, ODD["bank"])
        self.assertEqual(Counter(state.development_listdeck), Counter(dict(zip(DEV_CARDS, ODD["dev"]))))
        self.assertEqual(room.view(None, False)["cards"], ODD)
        room.new({"seats": ["ai", "ai", "ai"]})
        self.assertEqual(room.view(None, False)["cards"], STANDARD_CARDS)
        self.assertEqual(room.table.state.resource_freqdeck, [19] * 5)
        self.assertEqual(len(room.table.state.development_listdeck), 25)

    def test_bad_counts_are_refused(self):
        dev, bank = STANDARD_CARDS["dev"], STANDARD_CARDS["bank"]
        for bad in (
            [], "x", {}, {"dev": dev}, {"dev": dev, "bank": bank, "x": 1}, {"dev": dev[:4], "bank": bank},
            {"dev": [-1, 2, 2, 2, 5], "bank": bank}, {"dev": [31, 2, 2, 2, 5], "bank": bank},
            {"dev": dev, "bank": [9, 19, 19, 19, 19]}, {"dev": dev, "bank": [41, 19, 19, 19, 19]},
            {"dev": dev, "bank": [19.0, 19, 19, 19, 19]}, {"dev": [True, 2, 2, 2, 5], "bank": bank},
            {"dev": dev, "bank": ["19"] * 5}, {"dev": None, "bank": bank},
        ):  # fmt: skip
            with self.assertRaises(ValueError, msg=str(bad)):
                card_counts(bad)
        self.assertIsNone(card_counts(json.loads(json.dumps(STANDARD_CARDS))))

    def test_refused_request_keeps_the_current_game(self):
        room = self.room(seats=("ai", "ai", "ai"), cards=ODD)
        table = room.table
        with self.assertRaises(ValueError):
            room.new({"seats": ["ai"] * 3, "cards": {"dev": [99] * 5, "bank": [19] * 5}})
        self.assertIs(room.table, table)

    def test_page_uses_the_same_numbers(self):
        page = (ROOT / "catan_table.html").read_text(encoding="utf-8")
        compact = lambda d: "{" + ",".join(f"{k}:{json.dumps(list(v), separators=(',', ':'))}" for k, v in d.items()) + "}"
        self.assertIn("CARD_STD=" + compact(STANDARD_CARDS), page)
        self.assertIn("CARD_RANGE=" + compact(CARD_RANGE), page)

    def test_game_without_dev_cards_keeps_every_card(self):
        cards = {"dev": [0] * 5, "bank": [10] * 5}
        t = Table([{"name": f"P{i}", "ai": True} for i in range(3)], seed=3, nego=False, cards=cards)
        for _ in range(400):
            if t.winner is not None or t.ai_step() is None:
                break
            self.assertFalse(any(a.action_type.name == "BUY_DEVELOPMENT_CARD" for a in t.game.playable_actions))
            for i, r in enumerate(RESOURCES):
                held = sum(t.state.player_state[f"P{p}_{r}_IN_HAND"] for p in range(t.n))
                self.assertEqual(t.state.resource_freqdeck[i] + held, 10)
        self.assertGreater(t.log.turn, 5)
        self.assertEqual(t.log.data["cards"], cards)
        self.assertIn("カード枚数変更", t.log.data["name"])

    def test_standard_log_is_unchanged(self):
        t = Table([{"name": f"P{i}", "ai": True} for i in range(3)], seed=3)
        self.assertNotIn("cards", t.log.data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
