import random
import sys

# catanatron-play や play_negibot.py から使うときは Catanatron の、対局の画面（play_catan.py）では自作の catan_engine の型を使う
if "catanatron" in sys.modules:
    from catanatron import ActionType, Player
else:
    from catan_engine import ActionType, Player

# 優先度が高い順（数字が小さいほど優先）
PRIORITY = {
    ActionType.BUILD_CITY: 0,
    ActionType.BUILD_SETTLEMENT: 1,
    ActionType.BUY_DEVELOPMENT_CARD: 2,
    ActionType.PLAY_KNIGHT_CARD: 3,
    ActionType.PLAY_YEAR_OF_PLENTY: 3,
    ActionType.PLAY_MONOPOLY: 3,
    ActionType.PLAY_ROAD_BUILDING: 3,
    ActionType.BUILD_ROAD: 4,
}


class NegiBot(Player):
    """ねぎ塩の最初のボット：シンプルなルールで行動を選ぶ"""

    def decide(self, game, playable_actions):
        actions = list(playable_actions)
        if len(actions) == 1:
            return actions[0]

        # 初期配置：出目の確率の合計が一番大きい頂点に開拓地を置く
        if game.state.is_initial_build_phase:
            settlements = [a for a in actions if a.action_type == ActionType.BUILD_SETTLEMENT]
            if settlements:
                production = game.state.board.map.node_production
                return max(settlements, key=lambda a: sum(production[a.value].values()))
            return random.choice(actions)

        # 通常時：優先度の高い行動から選ぶ
        ranked = [a for a in actions if a.action_type in PRIORITY]
        if ranked:
            best = min(PRIORITY[a.action_type] for a in ranked)
            return random.choice([a for a in ranked if PRIORITY[a.action_type] == best])

        # 建てるものがなければ、銀行・港との交換を試す（半々の確率）
        trades = [a for a in actions if a.action_type == ActionType.MARITIME_TRADE]
        if trades and random.random() < 0.5:
            return random.choice(trades)

        # それもなければ、サイコロを振るかターン終了
        for t in (ActionType.ROLL, ActionType.END_TURN):
            for a in actions:
                if a.action_type == t:
                    return a
        return random.choice(actions)
