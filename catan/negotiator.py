"""NegiTrader: NegiBot2 に交渉（提案・返事・逆提案）を足したAI

考え方
  - 自分の得 … 交換したあとの勝率 ÷ 交換しないときの勝率。自分の番なら、そのあとの建設まで先読みして比べる
  - 相手の得 … 公開情報から推定した相手の手札で、相手の立場の勝率を同じ評価関数で計算する。
               相手が得をする分は、自分の勝率から差し引く
  - 提案     … 「自分の得 × 相手が受けそうな確率」がいちばん大きい交換を選ぶ

相手の手札の中身は見ない（HandTracker の推定だけを使う）。
資源は 木0 土1 羊2 麦3 鉄4 の順の5つの数で表す。
"""

import math
import sys

# catanatron-play や play_negibot.py から使うときは Catanatron の、対局の画面（play_catan.py）では自作の catan_engine の型を使う
if "catanatron" in sys.modules:
    from catanatron import ActionType
else:
    from catan_engine import ActionType

from negibot2 import EMPTY, NegiBot2, Planner, View

LEADER = 8  # この点数以上の相手とは交換しない


class QuickPlanner(Planner):
    """交渉の候補を何十通りも比べるための、軽い先読み"""

    BEAM = 4
    DEPTH = 3


def unit(*cards):
    out = [0] * 5
    for c in cards:
        out[c] += 1
    return tuple(out)


def swap(hand, lose, gain):
    return tuple(h - a + b for h, a, b in zip(hand, lose, gain))


def covers(hand, cost):
    return all(h >= c for h, c in zip(hand, cost))


def no_better(give, get, old_give, old_get):
    """もらう側から見て、(give, get) が前の案 (old_give, old_get) と同じか、それより悪い条件か"""
    return covers(old_give, give) and covers(get, old_get)


def never(q, give, get):
    return False


def whole_hand(est, total):
    """推定（小数）を、合計が total になる整数の手札に直す"""
    hand = [int(x + 1e-6) for x in est]
    order = sorted(range(5), key=lambda r: hand[r] - est[r])
    for r in (order * (total // 5 + 1))[: max(0, total - sum(hand))]:
        hand[r] += 1
    while sum(hand) > total:
        hand[max(range(5), key=lambda r: hand[r] - est[r])] -= 1
    return tuple(hand)


class Appraiser:
    """いまの局面で、いろいろな交換の損得を計算する"""

    def __init__(self, bot, game):
        self.bot, self.game = bot, game
        state = game.state
        self.me = bot.me
        self.my_turn = state.current_turn_index == self.me
        self.view = bot.view(game)
        self.hand = self.view.hand
        self.vp = self.view.vp
        self.others = {}  # 相手 -> (相手の立場のView, 手札, 勝率)
        self.memo = {}
        self.playable = {
            name
            for name, kind in (
                ("KNIGHT", ActionType.PLAY_KNIGHT_CARD),
                ("YEAR_OF_PLENTY", ActionType.PLAY_YEAR_OF_PLENTY),
                ("MONOPOLY", ActionType.PLAY_MONOPOLY),
                ("ROAD_BUILDING", ActionType.PLAY_ROAD_BUILDING),
            )
            if any(a.action_type == kind for a in game.playable_actions)
        }
        self.base = self.mine(self.hand)

    def mine(self, hand):
        """手札が hand になったときの、自分の勝率"""
        if hand not in self.memo:
            v = self.view.copy()
            v.hand = hand
            v.total = list(v.total)
            v.total[self.me] = sum(hand)
            v.cache = {}
            if self.my_turn:
                planner = QuickPlanner(self.bot.evaluate, self.bot.color, self.bot.tracker.est)
                value = planner.plan(v, self.playable)[0][0]
            else:
                value = self.bot.evaluate(v)
            self.memo[hand] = min(value, 1.0)
        return self.memo[hand]

    def rough(self, hand):
        """先読みなしの、手札だけを変えた勝率"""
        v = self.view.copy()
        v.hand = hand
        v.total = list(v.total)
        v.total[self.me] = sum(hand)
        return self.bot.evaluate(v)

    def other(self, q):
        if q not in self.others:
            v = View.from_game(self.game, self.bot.map_info, q)
            v.tempo = self.view.tempo
            v.hand = whole_hand(self.bot.tracker.est[q], v.total[q])
            v.devs = EMPTY  # 伏せたカードは見えない
            v.hidden_vp = 0
            self.others[q] = (v, v.hand, min(self.bot.evaluate(v), 0.98))
        return self.others[q]

    def other_after(self, q, lose, gain):
        v, hand, _ = self.other(q)
        w = v.copy()
        w.hand = tuple(max(0, x) for x in swap(hand, lose, gain))
        w.total = list(w.total)
        w.total[q] = sum(w.hand)
        w.cache = {}
        return min(self.bot.evaluate(w), 0.98)

    def deal(self, q, give, get):
        """q に give を渡して get をもらう交換の (自分の得, 相手の得)。どちらも1より大きければ得"""
        before = self.other(q)[2]
        after = self.other_after(q, get, give)
        mine = self.mine(swap(self.hand, give, get)) * (1 - after) / (1 - before)
        return mine / max(self.base, 1e-4), after / max(before, 1e-4)

    def has(self, q, cards):
        """q が cards を持っていそうな確率"""
        est = self.bot.tracker.est[q]
        p = 1.0
        for e, c in zip(est, cards):
            if c:
                p *= min(1.0, max(0.0, e - c + 1))
        return p


def accept_chance(gain):
    """相手の得から、受けてもらえそうな確率を見積もる"""
    return 1 / (1 + math.exp(-(gain - 1.06) / 0.03))


class NegiTrader(NegiBot2):
    LABEL = "NegiBot2（交渉あり）"
    ACCEPT = 1.04  # 自分の得がこれより大きければ受ける
    OFFER = 1.03
    IDEAS = 14  # 詳しく比べる提案の数

    def appraise(self, game):
        return Appraiser(self, game)

    def answer(self, game, partner, give, get, may_counter=True, refused=never):
        """partner から「give を出して get をもらう」交換（自分から見た向き）を持ちかけられたときの返事。
        ("yes", 得) / ("no", 理由) / ("counter", give, get)。refused は propose と同じ"""
        ap = self.appraise(game)
        if ap.vp[partner] >= LEADER:
            return ("no", "leader")
        payable = covers(ap.hand, give)
        if payable:
            mine, _ = ap.deal(partner, give, get)
            if mine > self.ACCEPT:
                return ("yes", mine)
        if may_counter and payable:
            better = self.counter(ap, partner, give, get, refused)
            if better:
                return ("counter", *better)
        return ("no", "pass")

    def counter(self, ap, partner, give, get, refused=never):
        """相手のほしいカード（give）はなるべくそのままで、もらうカードを変えた案を探す"""
        gives = {give}
        if sum(give) > 1:
            gives.update(unit(r) for r in range(5) if give[r])
        best, best_score = None, 0.0
        for g in gives:
            wants = {unit(r) for r in range(5)} | {unit(r, s) for r in range(5) for s in range(r, 5)}
            for want in wants:
                if any(a and b for a, b in zip(g, want)) or (g, want) == (give, get):
                    continue
                if refused(partner, g, want):
                    continue
                if sum(want) > sum(g) + 1 or ap.has(partner, want) < 0.6:
                    continue
                mine, theirs = ap.deal(partner, g, want)
                chance = accept_chance(theirs)
                if mine > self.ACCEPT and chance > 0.3 and (mine - 1) * chance > best_score:
                    best, best_score = (g, want), (mine - 1) * chance
        return best

    def propose(self, game, partners, refused=never):
        """自分の番に持ちかける交換を選ぶ。(give, get, 相手のリスト) か None。
        refused(相手, give, get) が True の案は、その相手には出さない"""
        ap = self.appraise(game)
        partners = [q for q in partners if ap.vp[q] < LEADER and ap.view.total[q] > 0]
        if not partners or ap.base >= 1.0:
            return None
        hand = ap.hand
        gives = {unit(r) for r in range(5) if hand[r]}
        gives |= {
            g for r in range(5) for s in range(r, 5) for g in [unit(r, s)] if covers(hand, g)
        }
        # 先読みは重いので、まず手札だけの評価で並べて、有望なものだけ詳しく比べる
        ideas = []
        for give in gives:
            for r in range(5):
                get = unit(r)
                if give[r]:
                    continue
                able = [q for q in partners if ap.has(q, get) > 0.3 and not refused(q, give, get)]
                if able:
                    ideas.append((ap.rough(swap(hand, give, get)), give, get, able))
        ideas.sort(key=lambda t: -t[0])
        best, best_score = None, 0.004
        for _, give, get, able in ideas[: self.IDEAS]:
            if ap.mine(swap(hand, give, get)) < ap.base * self.OFFER:
                continue
            good, score = [], 0.0
            for q in able:
                mine, theirs = ap.deal(q, give, get)
                if mine > self.OFFER:
                    good.append(q)
                    chance = accept_chance(theirs) * ap.has(q, get)
                    score = max(score, (mine - 1) * chance)
            if score > best_score:
                best, best_score = (give, get, good), score
        return best

    def choose(self, game, options):
        """成立させられる交換 [(鍵, 相手, give, get), ...] から選ぶ。どれも損なら None"""
        ap = self.appraise(game)
        best, best_value = None, 1.01
        for key, q, give, get in options:
            if ap.vp[q] >= LEADER or not covers(ap.hand, give):
                continue
            mine, _ = ap.deal(q, give, get)
            if mine > best_value:
                best, best_value = key, mine
        return best
