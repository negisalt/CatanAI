"""強化学習用の環境（rl フォルダ）のテスト"""

import csv
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl.agents import NegiAgent, RandomAgent
from rl.catan_env import (
    ACCEPT, ACTION_ID, ACTIONS, CANCEL, N_ACTIONS, OBS_LAYOUT, OBS_SIZE, REJECT, RESOURCES, TRADES,
    CatanEnv, SingleAgentEnv, random_board, replay_steps, start_agents,
)  # fmt: skip
from rl.run_log import RunLogger

WOOD, CLAY, SHEEP, WHEAT = [tuple(int(i == k) for i in range(5)) for k in range(4)]


def play(env, seed, check=None, agents=None):
    agents = agents or [RandomAgent(f"{seed}-{i}") for i in range(env.n)]
    env.reset(seed)
    start_agents(env, agents)
    while not env.done:
        action = agents[env.actor](env)
        out = env.step(action)
        if check:
            check(env, action, out)
    return env.record()


def set_hands(env, hands):
    for i, hand in enumerate(hands):
        for r, k in zip(RESOURCES, hand):
            env.state.player_state[f"P{i}_{r}_IN_HAND"] = k
    env.game.playable_actions = env.game._generate_playable_actions()
    env._refresh()


def main_phase(hands, **config):
    """席0の番の、サイコロを振ったあとにする"""
    env = CatanEnv(num_players=len(hands), **config)
    env.reset(1)
    while env.phase in ("settlement", "first_road"):
        env.step(env.legal_actions()[0])
    env.state.player_state["P0_HAS_ROLLED"] = True
    set_hands(env, hands)
    assert env.phase == "main" and env.actor == 0
    return env


def offer(give, get):
    return ACTION_ID["offer", (give, get)]


class TestGames(unittest.TestCase):
    def test_invariants(self):
        """どの局面でも、カードの枚数が合い、観測の大きさが同じで、できる行動が1つ以上ある"""
        for n in (3, 4):
            seen = set()

            def check(env, action, out):
                seen.add(ACTIONS[action][0])
                obs, rewards, terminated, truncated, _ = out
                self.assertEqual(len(obs), OBS_SIZE)
                self.assertEqual(len(rewards), n)
                hands = [env.table.hand(i) for i in range(n)]
                for r in range(5):
                    self.assertEqual(sum(h[r] for h in hands) + env.state.resource_freqdeck[r], 19)
                    self.assertTrue(all(h[r] >= 0 for h in hands))
                for i in range(n):
                    self.assertAlmostEqual(sum(env.tracker.est[i]), sum(hands[i]), places=5)
                self.assertEqual(bool(env.legal_actions()), not env.done)
                if terminated:
                    self.assertAlmostEqual(sum(rewards), 0)
                    self.assertGreaterEqual(env.vps()[env.winner], 10)

            for seed in range(4):
                play(CatanEnv(num_players=n), seed, check)
            self.assertEqual(seen, {name for name, _ in ACTIONS})

    def test_replay(self):
        """seed と手の並びから、同じ対局になる"""
        record = json.loads(json.dumps(play(CatanEnv(), 3)))
        for env, _ in replay_steps(record):
            pass
        again = json.loads(json.dumps(env.record()))
        self.assertEqual(again, record)

    def test_global_random_is_untouched(self):
        random.seed(1)
        want = random.random()
        random.seed(1)
        play(CatanEnv(max_turns=30, replay_every=1), 0)
        self.assertEqual(random.random(), want)

    def test_turn_limit(self):
        record = play(CatanEnv(max_turns=5), 0)
        self.assertEqual((record["result"], record["winner"], record["turns"]), ("turn_limit", None, 5))

    def test_no_negotiation(self):
        record = play(CatanEnv(negotiation=False, max_turns=100), 0)
        self.assertFalse({ACTIONS[a][0] for a in record["actions"]} & {"offer", "accept", "reject", "confirm", "cancel"})

    def test_negi_agents(self):
        record = play(CatanEnv(max_turns=20), 0, agents=[NegiAgent(), NegiAgent(), RandomAgent(0), RandomAgent(1)])
        self.assertTrue(record["actions"])


class TestFixedBoard(unittest.TestCase):
    CODE = random_board(1)

    @staticmethod
    def layout(env):
        m = env.state.board.map
        return [(t.resource, t.number) for t in m.land_tiles.values()], {k: sorted(v) for k, v in m.port_nodes.items()}

    def test_same_board_different_dice(self):
        env = CatanEnv(board=self.CODE, max_turns=30)
        first = play(env, 1)
        want = self.layout(env)
        second = play(env, 2)
        self.assertEqual(self.layout(env), want)
        self.assertEqual((first["board"], second["board"]), (self.CODE, self.CODE))
        self.assertNotEqual(first["actions"], second["actions"])

    def test_recorded_code_gives_the_same_board(self):
        env = CatanEnv()
        env.reset(5)
        want = self.layout(env)
        again = CatanEnv(board=env.record()["board"])
        again.reset(9)
        self.assertEqual(self.layout(again), want)

    def test_bad_board(self):
        with self.assertRaises(ValueError):
            CatanEnv(board=self.CODE[:-1] + ("0" if self.CODE[-1] != "0" else "1"))

    def test_placement_is_always_the_same(self):
        for n in (3, 4):
            envs = [CatanEnv(num_players=n, board=self.CODE, placement="auto") for _ in range(2)]
            placed = []
            for env, seed in zip(envs + envs[:1], (1, 2, 3)):
                env.reset(seed)
                self.assertEqual((env.phase, env.turns, env.actions), ("before_roll", 0, []))
                self.assertEqual(env.vps(), [2] * n)
                placed.append(env.placed)
            self.assertEqual(len(placed[0]), 4 * n)
            self.assertEqual(placed[1:], placed[:1] * 2)
            given = CatanEnv(num_players=n, board=self.CODE, placement=placed[0])
            given.reset(4)
            self.assertEqual(given.placed, placed[0])

    def test_replay_with_placement(self):
        for board in (self.CODE, None):
            record = json.loads(json.dumps(play(CatanEnv(board=board, placement="auto", max_turns=60), 3)))
            for env, _ in replay_steps(record):
                pass
            self.assertEqual(json.loads(json.dumps(env.record())), record)

    def test_bad_placement(self):
        with self.assertRaises(ValueError):
            CatanEnv(placement="negi")
        with self.assertRaises(ValueError):
            CatanEnv(placement=[0, 1]).reset(0)


class TestDevRules(unittest.TestCase):
    """発展カードの決まりが、対局の画面の標準と設定に合っている"""

    def kinds(self, env):
        env.state.player_state["P0_KNIGHT_IN_HAND"] = 2
        env.state.player_state["P0_MONOPOLY_IN_HAND"] = 2
        set_hands(env, [(1, 1, 0, 0, 0)] * 4)
        return {ACTIONS[a][0] for a in env.legal_actions()} & {"knight", "monopoly"}

    def test_before_the_roll(self):
        for early in (False, True):
            env = main_phase([(1, 1, 0, 0, 0)] * 4, early_dev=early)
            env.state.player_state["P0_HAS_ROLLED"] = False
            self.assertEqual(self.kinds(env), {"knight", "monopoly"} if early else set())

    def test_cards_per_turn(self):
        for free in (False, True):
            env = main_phase([(1, 1, 0, 0, 0)] * 4, free_knights=free)
            self.assertEqual(self.kinds(env), {"knight", "monopoly"})
            env.step(ACTION_ID["monopoly", "WOOD"])
            self.assertEqual(self.kinds(env), {"knight", "monopoly"})
            env.step(ACTION_ID["knight", None])
            env.step(env.legal_actions()[0])
            self.assertEqual(self.kinds(env), {"knight", "monopoly"} if free else {"monopoly"})

    def test_settings_are_recorded(self):
        env = CatanEnv(early_dev=True, free_knights=True, replay_every=1, max_turns=60)
        record = play(env, 2)
        self.assertTrue(record["replay"]["earlyDev"] and record["replay"]["freeKnights"])
        for again, _ in replay_steps(record):
            pass
        self.assertEqual((again.vps(), again.turns), (record["vps"], record["turns"]))


class TestTrades(unittest.TestCase):
    HANDS = [(2, 0, 0, 0, 0), (0, 1, 0, 0, 0), (0, 1, 1, 0, 0), (0, 0, 0, 0, 0)]

    def test_accept(self):
        env = main_phase(self.HANDS)
        env.step(offer(WOOD, CLAY))
        self.assertEqual((env.phase, env.actor), ("reply", 1))
        env.step(ACCEPT)
        self.assertEqual(env.actor, 2)
        env.step(ACCEPT)  # 席3は手札がないので、聞かずに断ったことになる
        self.assertEqual((env.phase, env.actor), ("choose", 0))
        self.assertEqual(env.legal_actions(), [ACTION_ID["confirm", 1], ACTION_ID["confirm", 2], CANCEL])
        env.step(ACTION_ID["confirm", 2])
        self.assertEqual([env.table.hand(i) for i in range(4)], [(1, 1, 0, 0, 0), (0, 1, 0, 0, 0), (1, 0, 1, 0, 0), (0,) * 5])
        self.assertEqual((env.phase, env.stats["trades"]), ("main", [1, 0, 1, 0]))

    def test_counter(self):
        env = main_phase(self.HANDS)
        env.step(offer(WOOD, CLAY))
        env.step(REJECT)
        env.step(offer(SHEEP, WOOD))  # 逆提案は、返事をする人から見た向き
        reply = env.observe()[OBS_LAYOUT["replies"]][2 * 14 : 3 * 14]
        self.assertEqual(reply, [0, 0, 0, 1] + [0, 0, 0.5, 0, 0] + [0.5, 0, 0, 0, 0])
        env.step(ACTION_ID["confirm", 2])
        self.assertEqual((env.table.hand(0), env.table.hand(2)), ((1, 0, 1, 0, 0), (1, 1, 0, 0, 0)))

    def test_unpayable_counter_cannot_be_confirmed(self):
        env = main_phase(self.HANDS)
        env.step(offer(WOOD, CLAY))
        env.step(offer(CLAY, WHEAT))  # 席0は麦を持っていない
        env.step(REJECT)
        self.assertEqual((env.phase, env.actor), ("main", 0))

    def test_same_offer_is_not_repeated(self):
        env = main_phase(self.HANDS, max_offers=5)
        env.step(offer(WOOD, CLAY))
        env.step(REJECT)
        env.step(REJECT)
        self.assertNotIn(offer(WOOD, CLAY), env.legal_actions())
        self.assertIn(offer(WOOD, SHEEP), env.legal_actions())

    def test_offer_limit_and_no_counter(self):
        env = main_phase(self.HANDS, max_offers=1, counter_offers=False)
        env.step(offer(WOOD, CLAY))
        self.assertEqual(env.legal_actions(), [ACCEPT, REJECT])
        env.step(REJECT)
        env.step(REJECT)
        self.assertFalse([a for a in env.legal_actions() if ACTIONS[a][0] == "offer"])

    def test_many_offers_in_a_turn(self):
        """提案の回数を増やしても、卓の上限で止まらない"""
        env = main_phase([(3, 3, 3, 3, 3)] * 4, max_offers=20)
        for _ in range(20):
            env.step(next(a for a in env.legal_actions() if ACTIONS[a][0] == "offer"))
            while env.phase == "reply":
                env.step(env.legal_actions()[0])  # 全員が逆提案する
            env.step(CANCEL)
        self.assertEqual(env.stats["offers"][0], 20)
        self.assertEqual(env.stats["counters"][1:], [20, 20, 20])

    def test_illegal_action(self):
        env = main_phase(self.HANDS)
        with self.assertRaises(ValueError):
            env.step(offer(WHEAT, CLAY))


class TestObservation(unittest.TestCase):
    def test_hidden_cards_do_not_leak(self):
        """相手の手札と伏せたカードの中身が変わっても、枚数が同じなら観測は変わらない"""
        env = main_phase([(1, 1, 0, 0, 0)] * 4)
        ps = env.state.player_state
        ps["P1_KNIGHT_IN_HAND"] = 1
        before, other = env.observe(0), env.observe(1)
        set_hands(env, [(1, 1, 0, 0, 0), (0, 0, 0, 1, 1), (1, 1, 0, 0, 0), (1, 1, 0, 0, 0)])
        ps["P1_KNIGHT_IN_HAND"], ps["P1_VICTORY_POINT_IN_HAND"] = 0, 1
        ps["P1_ACTUAL_VICTORY_POINTS"] += 1
        self.assertEqual(env.observe(0), before)
        self.assertNotEqual(env.observe(1), other)

    def test_mask(self):
        env = CatanEnv()
        env.reset(0)
        mask = env.action_mask()
        self.assertEqual(len(mask), N_ACTIONS)
        self.assertEqual([i for i, x in enumerate(mask) if x], env.legal_actions())

    def test_trades_are_valid(self):
        self.assertEqual(len(set(TRADES)), len(TRADES))
        self.assertTrue(all(not (a and b) for give, get in TRADES for a, b in zip(give, get)))


class TestSingleAgent(unittest.TestCase):
    def test_reward_and_seat(self):
        env = SingleAgentEnv([RandomAgent(i) for i in range(3)])
        for seed in range(4):
            _, info = env.reset(seed)
            total = 0
            done = env.env.done
            while not done:
                self.assertEqual(env.env.actor, env.seat)
                self.assertEqual(sum(info["action_mask"]), len(env.legal_actions()))
                _, reward, terminated, truncated, info = env.step(random.Random(seed).choice(env.legal_actions()))
                total += reward
                done = terminated or truncated
            want = 0 if info["winner"] is None else 1 if info["winner"] == env.seat else -1 / 3
            self.assertAlmostEqual(total, want)


class TestLog(unittest.TestCase):
    def test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            with RunLogger(Path(tmp) / "run") as log:
                env = CatanEnv(num_players=3, logger=log, replay_every=2)
                records = [play(env, seed) for seed in range(3)]
            folder = log.folder
            with open(folder / "games.csv", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(r["turns"]) for r in rows], [r["turns"] for r in records])
            self.assertEqual([r["winner"] for r in rows], ["" if r["winner"] is None else str(r["winner"]) for r in records])
            lines = [json.loads(x) for x in (folder / "actions.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([x["actions"] for x in lines], [r["actions"] for r in records])
            self.assertEqual(json.loads((folder / "summary.json").read_text(encoding="utf-8"))["games"], 3)
            self.assertEqual([p.name for p in sorted((folder / "replays").iterdir())], ["game_000001.json", "game_000003.json"])
            replay = json.loads((folder / "replays" / "game_000001.json").read_text(encoding="utf-8"))
            done = [e for e in replay["events"] if e["type"] == "trade" and e["result"] == "accepted"]
            self.assertEqual(len(done), sum(records[0]["trades"]) // 2)
            with self.assertRaises(FileExistsError):
                RunLogger(folder)


if __name__ == "__main__":
    unittest.main()
