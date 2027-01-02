"""決まった盤で学習したAI

NegiBot2 の先読みと交渉はそのままに、局面の良し悪しの見積もり（評価関数）だけを、1つの盤で学習し直したもの。
ふつうの特徴に、どの頂点・辺に自分の家と道があるか、盗賊がどのタイルか、何番目の席かを足して見る。
その盤の4人戦でしか使えない。最初に置く場所は、元の NegiBot2 と同じに決める。

重みは boards/<盤コード>.json。学習した盤を足すときは、同じ形のファイルを置く。
"""

import json
import math
from functools import lru_cache
from pathlib import Path

from negibot2 import Evaluator, edge_of, public_features, self_features
from negotiator import NegiTrader

FOLDER = Path(__file__).resolve().parent / "boards"
FORMAT = "catan-board-ai/1"
PLAYERS = 4
NODES, EDGES, TILES = 54, 72, 19
EXTRA = NODES * 2 + EDGES + TILES + PLAYERS  # 開拓地・都市・道・盗賊のタイル・席


class BoardEvaluator(Evaluator):
    """盤の上の場所も見る評価関数"""

    map = None

    def places(self, v, p):
        m = v.m
        if self.map is not m:
            edges = sorted({edge_of(a, b) for a in m.land for b in m.neighbors[a]})
            self.edge = {e: NODES * 2 + i for i, e in enumerate(edges)}
            self.tile = {c: NODES * 2 + EDGES + i for i, c in enumerate(m.tile_nodes)}
            self.map = m
        x = [0.0] * EXTRA
        for n in v.settlements[p]:
            x[n] = 1.0
        for n in v.cities[p]:
            x[NODES + n] = 1.0
        for e in v.roads[p]:
            x[self.edge[e]] = 1.0
        x[self.tile[v.robber]] = 1.0
        x[NODES * 2 + EDGES + TILES + p] = 1.0
        return x

    def __call__(self, v):
        me = v.me
        points = v.vp[me] + v.hidden_vp
        if points >= 10:
            return 2.0
        bonus = 0.2 if v.mystery and points == 9 else 0.0
        scores = []
        for q in range(v.n):
            if q == me:
                s = self.self_net(self_features(v) + self.places(v, q))
            else:
                key = (v.robber, q)  # 盗賊が動くと、止まっていない人の点も変わる
                s = v.cache.get(key)
                if s is None:
                    s = v.cache[key] = self.public_net(public_features(v, q) + self.places(v, q))
            scores.append(s)
        top = max(scores)
        exps = [math.exp(s - top) for s in scores]
        return bonus + (1 - bonus) * exps[me] / sum(exps)


class BoardTrader(NegiTrader):
    """学習した評価関数で打つ NegiTrader。clever は board_ai() が入れる"""

    LABEL = "NegiBot2（この盤で学習）"
    clever = None
    placing = False

    @property
    def evaluate(self):
        return NegiTrader.evaluate.fget(self) if self.placing else self.clever

    def decide(self, game, playable_actions):
        self.placing = game.state.is_initial_build_phase
        return super().decide(game, playable_actions)


def learned_boards():
    """学習した盤の盤コード"""
    return sorted(p.stem for p in FOLDER.glob("*.json"))


@lru_cache(4)
def board_ai(code):
    """その盤で学習したAIのクラス。なければ None"""
    if code not in learned_boards():
        return None
    path = FOLDER / f"{code}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != FORMAT or data.get("board") != code:
        raise ValueError(f"学習したAIのファイルが正しくありません: {path.name}")
    return type("BoardTrader", (BoardTrader,), {"clever": BoardEvaluator(path)})
