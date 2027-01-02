"""対戦相手。どれも「環境を受け取って、行動の番号を返すもの」

自分のAIを足すときは、同じ形の関数を作って AGENTS に名前を書く。
対局の始めに準備がいるなら、クラスにして start(env, seat) を持たせる。
"""

import json
import random
from functools import partial
from pathlib import Path

from rl.catan_env import ACCEPT, ACTIONS, CANCEL, OFFER0, REJECT, TRADES, ACTION_ID
from rl.policy import PolicyAgent, load_policy
from board_ai import PLAYERS, board_ai
from negotiator import NegiTrader

_TRADE_ID = {t: OFFER0 + i for i, t in enumerate(TRADES)}


class RandomAgent:
    """行動の種類をくじで選び、その中からまたくじで選ぶ（提案は数が多いので、そのまま選ぶと提案ばかりになる）"""

    name = "random"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def __call__(self, env):
        kinds = {}
        for a in env.legal_actions():
            kinds.setdefault(ACTIONS[a][0], []).append(a)
        return self.rng.choice(kinds[self.rng.choice(list(kinds))])


class NegiAgent:
    """対局の画面と同じAI（NegiBot2 に交渉を足したもの）"""

    name = "negi"
    cls = NegiTrader

    def __init__(self, seed=None):
        pass

    def start(self, env, seat):
        self.bot = self.cls(env.state.colors[seat])
        self.bot.before(env.game)
        env.state.players[seat] = self.bot  # ほかの席の行動も、ここから伝わる
        env.table.seats[seat]["ai"] = True
        self.no_offer = -1  # 提案したいものがなかったターン

    def __call__(self, env):
        bot, table, game, me = self.bot, env.table, env.game, env.actor
        legal = env.legal_actions()
        if env.phase == "reply":
            o = env.offer
            answer = bot.answer(game, o.frm, o.get, o.give, env.counter_offers, partial(table.was_refused, me))
            if answer[0] == "counter":
                found = _TRADE_ID.get(answer[1:], REJECT)
                return found if found in legal else REJECT
            return ACCEPT if answer[0] == "yes" else REJECT
        if env.phase == "choose":
            options = []
            for k in range(1, env.n):
                key = ACTION_ID["confirm", k]
                if key in legal:
                    q = (me + k) % env.n
                    o = env.counters.get(q)
                    give, get = (env.offer.give, env.offer.get) if o is None else (o.get, o.give)
                    options.append((key, q, give, get))
            best = bot.choose(game, options)
            return CANCEL if best is None else best
        can_offer = env.phase == "main" and legal[-1] >= OFFER0
        if can_offer and self.no_offer != env.turns and not bot.queue:
            others = [q for q in range(env.n) if q != me]
            found = bot.propose(game, others, partial(table.was_refused, me))
            action = found and _TRADE_ID.get(found[:2])
            if action in legal:
                return action
            self.no_offer = env.turns
        return env.encode(bot.decide(game, game.playable_actions))


OPENING_FORMAT = "catan-opening/1"


class OpeningAgent(NegiAgent):
    """opening.py で学習した場所に最初の開拓地と道を置き、そのあとは negi と同じに打つ"""

    def __init__(self, data, name="opening"):
        self.data, self.name = data, name

    def start(self, env, seat):
        if (self.data["board"], self.data["players"]) != (env.board, env.n):
            raise ValueError(f"この初期配置は、盤コード {self.data['board']} の{self.data['players']}人戦用です")
        super().start(env, seat)

    def __call__(self, env):
        if env.phase in ("settlement", "first_road"):  # 覚えのない形なら、negi に任せる
            action = self.data["moves"].get(",".join(map(str, env.actions)))
            if action in env.legal_actions():
                return action
        return super().__call__(env)


class LearnedAgent(NegiAgent):
    """対局の画面の「この盤で学習したAI」。学習した盤の4人戦でだけ使える"""

    name = "learned"

    def start(self, env, seat):
        self.cls = board_ai(env.board) if env.n == PLAYERS else None
        if self.cls is None:
            raise ValueError("learned は、catan/boards にある盤の4人戦で使ってください（--board に盤コードを書く）")
        super().start(env, seat)


AGENTS = {"random": RandomAgent, "negi": NegiAgent, "learned": LearnedAgent}


def make_agent(name, seed=None):
    """AGENTS の名前か、train.py の policy.json か opening.py の opening.json の場所から、AIを作る"""
    if name in AGENTS:
        return AGENTS[name](seed)
    if not name.endswith(".json"):
        raise ValueError(f"{'・'.join(AGENTS)} か、.json のファイルを書いてください")
    path = Path(name).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("format") == OPENING_FORMAT:
        return OpeningAgent(data, f"{path.parent.name}/{path.stem}")
    return PolicyAgent(load_policy(path)[0], seed, f"{path.parent.name}/{path.stem}")
