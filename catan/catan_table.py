"""カタンの卓：カタンのゲーム（catan_engine.py）に、プレイヤー間の交渉を足したもの

交渉のルール
  - サイコロを振ったあと、手番の人とほかの人の間でだけ交換できる
  - 手番の人は、全員か、選んだ人に提案できる。受けた人の中から相手を選んで成立させる
  - ほかの人は、手番の人にだけ提案できる。手番の人が受ければ、その場で成立する
  - 提案には「受ける・断る・逆提案」で返事をする
  - ただであげる交換と、同じ資源どうしの交換はできない

席は 0..n-1 の番号（手番の順）で表す。資源は 木0 土1 羊2 麦3 鉄4 の順の5つの数。
"""

from collections import Counter
from dataclasses import dataclass, field
from functools import partial

from catan_engine import (
    BASE_MAP_TEMPLATE,
    RESOURCES,
    ROAD,
    Action,
    ActionPrompt,
    ActionType,
    CatanMap,
    Color,
    Game,
    Player,
    build_map,
    initialize_tiles,
)

from catan_log import GameLog, Geometry, bag
from negibot2 import HandTracker
from negotiator import NegiTrader, covers, no_better

FRAME = Geometry(build_map("BASE"))  # タイル・頂点・辺・港の位置と番号（どの盤でも同じ）


def custom_map(tiles, ports):
    """自分で作った配置から盤を作る

    tiles: 番号順の [資源, 数字] が19個（砂漠は ["desert", None]）
    ports: {辺の番号: 資源か "any"}。港の場所は決まっていて、種類だけを選べる
    """
    if not isinstance(tiles, list) or len(tiles) != 19 or not isinstance(ports, dict) or len(ports) != len(FRAME.ports):
        raise ValueError("盤の配置が正しくありません")
    names = {r.lower(): r for r in RESOURCES}
    base = BASE_MAP_TEMPLATE
    try:
        kinds, numbers = [], []
        for item in tiles:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("盤の配置が正しくありません")
            r, n = item
            if not isinstance(r, str):
                raise ValueError("盤の配置が正しくありません")
            kinds.append(None if r == "desert" else names[r])
            numbers.append(n)
        port_kinds = {}
        for e, r in ports.items():
            if not isinstance(r, str):
                raise ValueError("盤の配置が正しくありません")
            if type(e) is int:
                edge_id = e
            elif isinstance(e, str) and e.isdigit() and (e == "0" or not e.startswith("0")):
                edge_id = int(e)
            else:
                raise ValueError("盤の配置が正しくありません")
            if edge_id in port_kinds:
                raise ValueError("盤の配置が正しくありません")
            port_kinds[edge_id] = None if r == "any" else names[r]
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("盤の配置が正しくありません") from None
    if Counter(kinds) != Counter(base.tile_resources):
        raise ValueError("盤の資源の枚数が合いません")
    if any(n is not None and type(n) is not int for n in numbers) or any(
        (r is None) != (n is None) for r, n in zip(kinds, numbers)
    ):
        raise ValueError("数字は、砂漠以外のタイルに1つずつ置いてください")
    if Counter(n for n in numbers if n is not None) != Counter(base.numbers):
        raise ValueError("盤の数字の枚数が合いません")
    if set(port_kinds) != set(FRAME.ports):
        raise ValueError("港の場所が、この卓の盤と違います")
    if Counter(port_kinds.values()) != Counter(base.port_resources):
        raise ValueError("港の数が合いません")

    # Catanatronは、渡したリストの後ろから順に置いていく
    spots = [FRAME.tile_id[c] - 1 for c in base.topology if c in FRAME.tile_id]
    return CatanMap.from_tiles(
        initialize_tiles(
            base,
            [numbers[i] for i in spots if numbers[i] is not None][::-1],
            [port_kinds[e] for e in FRAME.ports][::-1],
            [kinds[i] for i in spots][::-1],
            "random",
        )
    )


class Human(Player):
    IS_BOT = False


# ============================================================ 公式ルールに合わせたゲーム
class OfficialGame(Game):
    """公式ルール準拠のゲーム（最長交易路の正確な計算・自ターン勝利は catan_engine.Game に統合済み）"""


# ============================================================ 交渉
@dataclass
class Offer:
    """frm が give を出し、get をもらう提案"""

    id: int
    frm: int
    to: list
    give: tuple
    get: tuple
    parent: "Offer | None" = None
    replies: dict = field(default_factory=dict)  # 席 -> wait / yes / no / counter
    notes: dict = field(default_factory=dict)  # 席 -> 断った理由
    status: str = "open"  # open / accepted / rejected / countered / withdrawn
    partner: int | None = None

    @property
    def depth(self):
        return 0 if self.parent is None else self.parent.depth + 1


class TableLog(GameLog):
    """交渉の結果（断られた・取り下げた・逆提案も）を、記録アプリの形式で残す"""

    deal = None

    def trade(self, state, p, kind, value):
        self.write_offer(self.deal)

    def write_offer(self, o):
        cards = [bag([r for r, k in zip(RESOURCES, part) for _ in range(k)]) for part in (o.give, o.get)]
        extra = {} if o.partner is None else {"with": o.partner}
        self.add(
            "trade", o.frm, to=o.to[0] if len(o.to) == 1 else -1,
            give=cards[0], get=cards[1], result=o.status, **extra,
        )  # fmt: skip


class Table:
    AI = NegiTrader
    MAX_OFFERS = 2  # AIが1ターンに自分から提案する回数
    MAX_DEPTH = 3  # 逆提案の逆提案…は、AIはここまで
    MAX_TURN_OFFERS = 40  # 1ターン全体の提案上限（メモリ・ログ肥大化防止）
    MAX_PLAYER_TURN_OFFERS = 15  # 1人の1ターンあたり提案上限
    MAX_HUMAN_DEPTH = 10  # 逆提案チェーンの最大深さ

    def __init__(self, seats, title=None, keep_log=True, seed=None, game_players=None, catan_map=None, nego=True, open_hands=False, cards=None, early_dev=False, free_knights=False, ai=None):
        """seats: [{"name": 名前, "ai": bool}, ...]。手番の順はくじで決まる。catan_map がなければ盤はランダム。nego=False なら交渉なし、open_hands=True なら全員の資源カードが見える。
        cards={"dev": 発展カードの枚数, "bank": 銀行の資源の枚数} なら、カードの枚数を標準から変える。
        early_dev=True なら、サイコロを振る前にも発展カードを使える。騎士は1ターンに1枚まで（free_knights=True なら何枚でも）、
        ほかの発展カードは何枚でも使える。ai は、AIの席に使うクラス（省略すると AI）"""
        self.AI = ai or self.AI
        colors = list(Color)[: len(seats)]
        by_color = dict(zip(colors, seats))
        players = game_players or [
            (self.AI if s["ai"] else Human)(c) for c, s in by_color.items()
        ]
        kwargs = {"early_dev": early_dev, "dev_limit": None if free_knights else "knight"}
        if seed is not None:
            kwargs["seed"] = seed
        if cards:
            kwargs.update(dev_counts=cards["dev"], bank=cards["bank"])
        self.game = OfficialGame(players, catan_map=catan_map or build_map("BASE"), **kwargs)
        self.state = self.game.state
        self.n = len(seats)
        self.stock = tuple(self.state.resource_freqdeck)  # 対局に使う資源カードの枚数
        self.seats = [by_color[c] for c in self.state.colors]
        self.nego, self.open_hands = nego, open_hands
        self.thinker = None  # ai_step で考えたAIの席
        self.offers = []  # このターンの提案（古い順）
        self.next_id = 1
        self.made = 0  # このターンにAIが提案した回数
        self.given_up = set()  # このターンに、AIが自分で取り下げた提案
        self.dice = None
        self.public = HandTracker(self.game, -1)  # 誰からも見える情報だけの推定（交代用）
        self.log = None
        if keep_log:
            names = {c: s["name"] for c, s in by_color.items()}
            self.log = TableLog(self.game, names, title or f"交渉{'あり' if nego else 'なし'}{'・手札公開' if open_hands else ''}{'・カード枚数変更' if cards else ''}{'・振る前の発展カードあり' if early_dev else ''}{'・騎士は何度でも' if free_knights else ''}{'・この盤で学習したAI' if ai else ''}の対戦")
            self.log.data["earlyDev"] = early_dev  # サイコロを振る前に発展カードを使える対局か
            self.log.data["freeKnights"] = free_knights  # 騎士を1ターンに何度でも使える対局か
            self.log.data["freeDevs"] = True  # 騎士のほかの発展カードを、1ターンに何度でも使える対局か（前の記録にはない）
            if cards:
                self.log.data["cards"] = cards

    # ---- いまの状況
    @property
    def turn(self):
        return self.state.current_turn_index

    @property
    def actor(self):
        """いま行動を決める席"""
        return self.state.current_player_index

    @property
    def winner(self):
        color = self.game.winning_color()
        return None if color is None else self.state.color_to_index[color]

    def is_ai(self, i):
        return self.seats[i]["ai"]

    def player(self, i):
        return self.state.players[i]

    def hand(self, i):
        return tuple(self.state.player_state[f"P{i}_{r}_IN_HAND"] for r in RESOURCES)

    def can_trade(self):
        return (
            self.nego
            and self.winner is None
            and self.state.current_prompt == ActionPrompt.PLAY_TURN
            and self.state.player_state[f"P{self.turn}_HAS_ROLLED"]
            and not self.state.is_road_building
        )

    def open_offers(self):
        return [o for o in self.offers if o.status == "open"]

    # ---- ゲームの行動
    def play(self, action, validate=True):
        """行動を1つ進める"""
        if self.winner is not None:
            raise ValueError("対局は終わっています")
        if validate and action not in self.game.playable_actions:
            raise ValueError("いまはできない行動です")
        if action.action_type == ActionType.END_TURN:
            for o in self.open_offers():
                self.close(o, "withdrawn")
        self.public.update(self.game, action)
        for p in self.state.players:
            p.step(self.game, action)
        record = self.game.execute(action, validate_action=False)
        if action.action_type == ActionType.ROLL:
            self.dice = tuple(record.result)
        if action.action_type == ActionType.END_TURN:
            self.offers, self.made, self.given_up = [], 0, set()
            self.dice = None
        self.drop_impossible()
        self.write_log(action)
        return record

    def write_log(self, action=None):
        if self.log is None:
            return
        self.log.update(self.game)
        if self.log.finished or (action and action.action_type == ActionType.END_TURN):
            try:
                self.log.save()
            except OSError as error:
                print(f"警告: 対局記録の保存に失敗しました: {error}")

    # ---- 交渉の操作
    def propose(self, frm, to, give, get, parent=None):
        give, get, to = tuple(give), tuple(get), sorted(set(to))
        if not self.nego:
            raise ValueError("この対局は交渉なしです")
        if not self.can_trade():
            raise ValueError("いまは交渉できません（サイコロを振ったあとにできます）")
        if not to or frm in to or any(not 0 <= q < self.n for q in to):
            raise ValueError("交渉の相手が正しくありません")
        if frm != self.turn and to != [self.turn]:
            raise ValueError("手番の人にだけ提案できます")
        if any(not 0 <= k <= m for part in (give, get) for k, m in zip(part, self.stock)):
            raise ValueError("枚数が正しくありません")
        if not sum(give) or not sum(get):
            raise ValueError("出すカードともらうカードを、1枚以上ずつ選んでください")
        if any(a and b for a, b in zip(give, get)):
            raise ValueError("同じ資源どうしは交換できません")
        if not covers(self.hand(frm), give):
            raise ValueError("手札が足りません")
        if parent is not None and (
            parent.status != "open" or parent.replies.get(frm) != "wait" or to != [parent.frm]
        ):
            raise ValueError("この提案には、もう逆提案できません")
        if parent is not None and parent.depth >= self.MAX_HUMAN_DEPTH:
            raise ValueError("逆提案の回数が上限に達しました")
        if len(self.offers) >= self.MAX_TURN_OFFERS or sum(1 for o in self.offers if o.frm == frm) >= self.MAX_PLAYER_TURN_OFFERS:
            raise ValueError("このターンの交渉回数が上限に達しました")
        for o in self.open_offers():
            if o.frm == frm:
                self.close(o, "withdrawn")  # 出せる提案は1人1つ
        offer = Offer(self.next_id, frm, to, give, get, parent, {q: "wait" for q in to})
        self.next_id += 1
        self.offers.append(offer)
        if parent is not None:
            parent.replies[frm] = "counter"
            self.settle_replies(parent)
        return offer

    def find(self, offer_id):
        if type(offer_id) is not int:
            raise ValueError("この提案は、もう終わっています")
        for o in self.offers:
            if o.id == offer_id and o.status == "open":
                return o
        raise ValueError("この提案は、もう終わっています")

    def reply(self, seat, offer, yes, note=""):
        if not self.can_trade():
            raise ValueError("いまは交渉できません")
        if offer.status != "open" or offer.replies.get(seat) != "wait":
            raise ValueError("この提案には、もう返事ができません")
        if not yes:
            offer.replies[seat] = "no"
            offer.notes[seat] = note
            self.settle_replies(offer)
            return
        if not covers(self.hand(seat), offer.get):
            raise ValueError("手札が足りません")
        if seat == self.turn:
            self.complete(offer, seat)
        else:
            offer.replies[seat] = "yes"

    def settle_replies(self, offer):
        """全員が断ったか逆提案したら、その提案は終わり"""
        if any(r in ("wait", "yes") for r in offer.replies.values()):
            return
        if len(offer.to) == 1 and offer.replies[offer.to[0]] == "counter":
            offer.partner = offer.to[0]
            self.close(offer, "countered")
        else:
            self.close(offer, "rejected")

    def confirm(self, seat, offer, partner):
        """提案した手番の人が、受けた人の中から相手を選ぶ"""
        if not self.can_trade():
            raise ValueError("いまは交換できません")
        if type(partner) is not int or offer.status != "open" or seat != offer.frm or offer.replies.get(partner) != "yes":
            raise ValueError("その相手とは成立させられません")
        self.complete(offer, partner)

    def withdraw(self, seat, offer):
        if not self.can_trade():
            raise ValueError("いまは交渉できません")
        if offer.status != "open" or seat != offer.frm:
            raise ValueError("取り下げられません")
        self.close(offer, "withdrawn")

    def complete(self, offer, partner):
        if not self.can_trade():
            raise ValueError("いまは交換できません")
        if not covers(self.hand(offer.frm), offer.give) or not covers(self.hand(partner), offer.get):
            raise ValueError("手札が足りなくなったので、成立しません")
        offer.status, offer.partner = "accepted", partner
        if offer.frm == self.turn:
            give, get, other = offer.give, offer.get, partner
        else:
            give, get, other = offer.get, offer.give, offer.frm
        colors = self.state.colors
        if self.log:
            self.log.deal = offer
        action = Action(
            colors[self.turn], ActionType.CONFIRM_TRADE, (*give, *get, colors[other])
        )
        self.play(action, validate=False)
        for i in (self.turn, other):
            if self.is_ai(i):
                self.player(i).queue = []  # 手札が変わったので考え直す

    def close(self, offer, status):
        offer.status = status
        if self.log:
            self.log.update(self.game)
            self.log.write_offer(offer)

    def was_refused(self, frm, q, give, get):
        """frm の案を q に出しても無駄か。このターンに q が断った（逆提案で返した）案と同じか、
        q にとってそれより悪い案と、frm が自分で取り下げた案はもう出さない"""
        return (frm, give, get) in self.given_up or any(
            o.frm == frm and o.replies.get(q) in ("no", "counter") and no_better(give, get, o.give, o.get)
            for o in self.offers
        )

    def drop_impossible(self):
        """手札が変わって出せなくなった提案や、交渉フェイズ外の提案を片づける"""
        can = self.can_trade()
        for o in self.open_offers():
            if not can or not covers(self.hand(o.frm), o.give):
                self.close(o, "withdrawn")
                continue
            for q, r in list(o.replies.items()):
                if r == "yes" and not covers(self.hand(q), o.get):
                    o.replies[q] = "no"
                    o.notes[q] = "pass"
            self.settle_replies(o)

    # ---- 人が抜けたとき
    def replace_with_ai(self, i, name):
        bot = self.AI(self.state.colors[i])
        bot.before(self.game)
        bot.tracker.est = [list(e) for e in self.public.est]
        bot.tracker.est[i] = [float(k) for k in self.hand(i)]
        self.state.players[i] = bot
        self.seats[i].update(ai=True, name=name)
        if self.log:
            self.log.data["players"][i]["name"] = name

    # ---- AIを1手だけ動かす
    def ai_step(self, act=True):
        """AIがすることがあれば1つ進め、その種類を返す（なければ None）。act=False なら調べるだけ"""
        if self.winner is not None:
            return None
        trading = self.can_trade()
        if trading:
            mine = [o for o in self.open_offers() if o.frm == self.turn]
            for o in self.open_offers():
                for q, r in o.replies.items():
                    if r != "wait" or not self.is_ai(q):
                        continue
                    if q == self.turn and mine:
                        continue  # 自分の提案への返事がそろってから、まとめて決める
                    self.thinker = q
                    if act:
                        self.ai_reply(q, o)
                    return "reply"
            if self.is_ai(self.turn) and mine:
                if any("wait" in o.replies.values() for o in mine):
                    return None  # 人の返事を待つ
                self.thinker = self.turn
                if act:
                    self.ai_choose(mine[0])
                return "choose"
        if not self.is_ai(self.actor):
            return None
        i = self.thinker = self.actor
        first = self.game.playable_actions[0].action_type if self.game.playable_actions else None
        if act:
            if trading and self.made < self.MAX_OFFERS and self.ai_propose(i):
                return "offer"
            bot = self.player(i)
            self.play(bot.decide(self.game, self.game.playable_actions))
        return "discard" if first == ActionType.DISCARD_RESOURCE else "move"

    def ai_propose(self, i):
        bot = self.player(i)
        if not hasattr(bot, "propose") or bot.queue:
            return False
        found = bot.propose(self.game, [q for q in range(self.n) if q != i], partial(self.was_refused, i))
        if not found:
            self.made = self.MAX_OFFERS
            return False
        give, get, partners = found
        self.made += 1
        self.propose(i, partners, give, get)
        return True

    def ai_reply(self, q, offer):
        may = offer.depth < self.MAX_DEPTH
        if self.is_ai(offer.frm) and offer.depth:
            may = False
        answer = self.player(q).answer(self.game, offer.frm, offer.get, offer.give, may, partial(self.was_refused, q))
        if answer[0] == "yes":
            self.reply(q, offer, True)
        elif answer[0] == "counter":
            self.propose(q, [offer.frm], answer[1], answer[2], offer)
        else:
            self.reply(q, offer, False, answer[1])

    def ai_choose(self, offer):
        """返事がそろった自分の提案と、届いている逆提案の中から、いちばん得なものを成立させる"""
        i = offer.frm
        options = [
            ((offer, q), q, offer.give, offer.get) for q, r in offer.replies.items() if r == "yes"
        ]
        coming = [o for o in self.open_offers() if o.to == [i]]
        options += [((o, i), o.frm, o.get, o.give) for o in coming]
        best = self.player(i).choose(self.game, options)
        if best is None:
            self.given_up.add((i, offer.give, offer.get))
            self.close(offer, "withdrawn")
            return  # 届いている提案には、このあと1つずつ返事をする
        picked, partner = best
        if picked is offer:
            self.confirm(i, offer, partner)
        else:
            self.close(offer, "withdrawn")
            self.reply(i, picked, True)
