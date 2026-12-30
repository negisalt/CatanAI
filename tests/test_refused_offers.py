"""断られた交渉より相手に不利な条件を、AIが出し直さないことのテスト"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "catan")]

import catan_engine as ce
from catan_table import Table
from negotiator import swap

WOOD, WOOD2, WOOD3 = (1, 0, 0, 0, 0), (2, 0, 0, 0, 0), (3, 0, 0, 0, 0)
CLAY, CLAY2 = (0, 1, 0, 0, 0), (0, 2, 0, 0, 0)
SHEEP, WHEAT = (0, 0, 1, 0, 0), (0, 0, 0, 1, 0)
HAND = (4, 4, 4, 4, 4)


class FakeAppraiser:
    """likes にある交換だけを、書いてある得の大きさで気に入る"""

    def __init__(self, likes, n):
        self.likes, self.hand, self.base = likes, HAND, 0.5
        self.vp, self.view = [2] * n, SimpleNamespace(total=[sum(HAND)] * n)

    def mine(self, hand):
        return 0.9

    def rough(self, hand):
        return max((v for (g, t), v in self.likes.items() if swap(HAND, g, t) == hand), default=0.0)

    def has(self, q, cards):
        return 1.0

    def deal(self, q, give, get):
        return self.likes.get((give, get), 0.5), 1.2


class TestRefusedOffers(unittest.TestCase):
    def setUp(self):
        self.table = Table([{"name": f"P{i}", "ai": True} for i in range(3)], keep_log=False, seed=5)
        while self.table.state.is_initial_build_phase:
            self.table.ai_step()
        self.main_phase()

    def main_phase(self):
        """席0の番の、サイコロを振ったあとにする。席0だけがAIで、返事はテストが決める"""
        t, s = self.table, self.table.state
        s.current_turn_index = s.current_player_index = 0
        s.current_prompt = ce.ActionPrompt.PLAY_TURN
        for i in range(t.n):
            t.seats[i]["ai"] = i == 0
            for r, k in zip(ce.RESOURCES, HAND):
                s.player_state[f"P{i}_{r}_IN_HAND"] = k
        s.player_state["P0_HAS_ROLLED"] = True
        t.game.playable_actions = t.game._generate_playable_actions()
        t.player(0).queue = []

    def likes(self, seat, likes):
        self.table.player(seat).appraise = lambda game: FakeAppraiser(likes, self.table.n)

    def ai_offer(self, likes):
        """席0のAIに提案させ、(give, get, 宛先) を返す。しなければ None"""
        t = self.table
        self.likes(0, likes)
        t.made = 0
        if not t.ai_propose(0):
            return None
        o = t.offers[-1]
        return o.give, o.get, o.to

    def refuse(self, *seats):
        for q in seats:
            self.table.reply(q, self.table.offers[-1], False, "human")

    def test_worse_offer_is_not_repeated(self):
        self.assertEqual(self.ai_offer({(WOOD2, CLAY): 1.5}), (WOOD2, CLAY, [1, 2]))
        self.refuse(1, 2)
        self.assertIsNone(self.ai_offer({(WOOD, CLAY): 1.6}))

    def test_same_offer_is_not_repeated(self):
        self.ai_offer({(WOOD, CLAY): 1.5})
        self.refuse(1, 2)
        self.assertIsNone(self.ai_offer({(WOOD, CLAY): 1.5}))

    def test_next_best_idea_is_used_instead(self):
        self.ai_offer({(WOOD2, CLAY): 1.5})
        self.refuse(1, 2)
        self.assertEqual(self.ai_offer({(WOOD, CLAY): 1.6, (WOOD, WHEAT): 1.2}), (WOOD, WHEAT, [1, 2]))

    def test_better_or_different_offer_is_allowed(self):
        self.ai_offer({(WOOD, CLAY): 1.5})
        self.refuse(1, 2)
        self.assertEqual(self.ai_offer({(WOOD2, CLAY): 1.3}), (WOOD2, CLAY, [1, 2]))
        self.refuse(1, 2)
        self.assertEqual(self.ai_offer({(SHEEP, CLAY): 1.3}), (SHEEP, CLAY, [1, 2]))

    def test_only_the_player_who_refused_is_left_out(self):
        self.ai_offer({(WOOD2, CLAY): 1.5})
        self.refuse(1)
        self.table.reply(2, self.table.offers[-1], True)
        self.likes(0, {})  # 受けてもらえたが、気が変わって取り下げる
        self.table.ai_step()
        self.assertEqual(self.table.offers[-1].status, "withdrawn")
        self.assertEqual(self.ai_offer({(WOOD, CLAY): 1.6}), (WOOD, CLAY, [2]))

    def test_refusal_is_remembered_when_someone_else_accepts(self):
        self.ai_offer({(WOOD2, CLAY): 1.5})
        self.refuse(1)
        self.table.reply(2, self.table.offers[-1], True)
        self.table.confirm(0, self.table.offers[-1], 2)
        self.assertEqual(self.ai_offer({(WOOD, CLAY): 1.6}), (WOOD, CLAY, [2]))

    def test_withdrawn_offer_is_not_repeated(self):
        self.ai_offer({(WOOD2, CLAY): 1.5})
        for q in (1, 2):
            self.table.reply(q, self.table.offers[-1], True)
        self.likes(0, {})
        self.table.ai_step()
        self.assertIsNone(self.ai_offer({(WOOD2, CLAY): 1.5}))

    def test_offer_answered_by_a_counter_counts_as_refused(self):
        t = self.table
        self.ai_offer({(WOOD2, CLAY): 1.5})
        self.refuse(2)
        t.propose(1, [0], CLAY, WOOD3, parent=t.offers[-1])
        # 席0の逆提案も、元の案（木2→土1）より下げない
        self.likes(0, {(WOOD, CLAY): 1.6, (WOOD, CLAY2): 1.7, (WOOD, WHEAT): 1.2})
        t.ai_reply(0, t.offers[-1])
        self.assertEqual((t.offers[-1].give, t.offers[-1].get), (WOOD, WHEAT))
        self.refuse(1)
        self.assertIsNone(self.ai_offer({(WOOD, CLAY): 1.6}))

    def test_ai_counter_is_not_lowered_after_refusal(self):
        """手番の人からの提案に、AI（席1）が逆提案で返すとき"""
        t = self.table
        self.likes(1, {(WOOD, CLAY): 1.5})
        t.ai_reply(1, t.propose(0, [1], SHEEP, WOOD))
        self.assertEqual((t.offers[-1].give, t.offers[-1].get), (WOOD, CLAY))
        self.refuse(0)
        self.likes(1, {(WOOD, CLAY): 1.5, (WOOD, CLAY2): 1.6})  # もらう枚数だけ増やした案
        offer = t.propose(0, [1], SHEEP, WOOD)
        t.ai_reply(1, offer)
        self.assertEqual(offer.status, "rejected")
        # 相手が自分で出した案は「断られた案」ではないので、別の案は返せる
        self.likes(1, {(WOOD, WHEAT): 1.5})
        t.ai_reply(1, t.propose(0, [1], SHEEP, WOOD))
        self.assertEqual((t.offers[-1].give, t.offers[-1].get), (WOOD, WHEAT))

    def test_forgotten_on_the_next_turn(self):
        self.ai_offer({(WOOD2, CLAY): 1.5})
        self.refuse(1, 2)
        self.table.play(ce.Action(self.table.state.colors[0], ce.ActionType.END_TURN, None))
        self.main_phase()
        self.assertEqual(self.ai_offer({(WOOD, CLAY): 1.6}), (WOOD, CLAY, [1, 2]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
