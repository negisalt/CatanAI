"""戦い方の学習（rl/policy.py と rl/train.py）のテスト"""

import csv
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from rl.agents import make_agent
from rl.catan_env import ACTIONS, CatanEnv, random_board
from rl.policy import F, N, NAMES, PolicyAgent, candidates, load_policy, probabilities, save_policy
from rl.train import N_STATE, get_env, learn_games, state_features
from test_rl_env import main_phase, offer, set_hands, CLAY, WOOD


class TestPolicy(unittest.TestCase):
    def test_candidates_are_legal_everywhere(self):
        for n in (3, 4):
            env = CatanEnv(num_players=n)
            agent = PolicyAgent(seed=1)
            env.reset(1)
            kinds = set()
            while not env.done:
                ids, feats, names = candidates(env)
                self.assertTrue(ids)
                self.assertLessEqual(set(ids), set(env.legal_actions()))
                self.assertTrue(all(0 <= i < N for f in feats for i, _ in f))
                self.assertAlmostEqual(sum(probabilities([0.3] * N, feats, names)), 1)
                self.assertEqual(len(state_features(env, env.actor)), N_STATE)
                kinds |= set(names)
                env.step(agent(env))
            self.assertLessEqual({"offer", "counter", "accept", "confirm", "robber", "city", "end"}, kinds)

    def test_hidden_cards_do_not_change_the_choice(self):
        env = main_phase([(1, 1, 0, 0, 0)] * 4)
        want = candidates(env), state_features(env, 0)
        set_hands(env, [(1, 1, 0, 0, 0), (0, 0, 0, 1, 1), (0, 2, 0, 0, 0), (1, 1, 0, 0, 0)])
        env.state.player_state["P1_ACTUAL_VICTORY_POINTS"] += 1
        self.assertEqual((candidates(env), state_features(env, 0)), want)

    def test_hand_features(self):
        """木2枚から、木と土を換えると、道の材料がそろう"""
        env = main_phase([(2, 0, 0, 0, 0), (0, 1, 0, 0, 0), (0, 1, 0, 0, 0), (0, 1, 0, 0, 0)])
        ids, feats, _ = candidates(env)
        f = dict(feats[ids.index(offer(WOOD, CLAY))])
        self.assertEqual((f[F["near_road"]], f[F["near_settlement"]]), (1, 1))

    def test_weights_change_the_choice(self):
        env = main_phase([(1, 1, 1, 3, 3)] * 4)
        for name in ("city", "buy_dev"):
            w = [0.0] * N
            w[F[name]] = 50
            self.assertEqual(ACTIONS[PolicyAgent(w, 0)(env)][0], name)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            weights = [round(random.Random(i).random(), 5) for i in range(N)]
            save_policy(path, weights, board="x")
            self.assertEqual(load_policy(path)[0], weights)
            self.assertEqual(make_agent(str(path)).weights, weights)
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_policy(path)


class TestTrain(unittest.TestCase):
    CONFIG = {"num_players": 4, "board": random_board(1), "placement": "auto", "max_turns": 80}

    def test_learning_is_reproducible(self):
        job = ([0.1] * N, [0.0] * N_STATE, 0.01, 0.05, [1, 2])
        first, second = learn_games(job, self.CONFIG), learn_games(job, self.CONFIG)
        self.assertEqual(first, second)
        self.assertTrue(any(first["grad"]) and any(first["value_grad"]))
        self.assertEqual(get_env({**self.CONFIG, "vp_reward": 0.05}).board, self.CONFIG["board"])

    def test_gradient_matches_numbers(self):
        """選びやすくする向きの計算が、確率を少しずつ変えて測った傾きと合う"""
        env = main_phase([(1, 1, 1, 3, 3)] * 4)
        _, feats, kinds = candidates(env)
        rng = random.Random(0)
        w = [rng.uniform(-1, 1) for _ in range(N)]
        p = probabilities(w, feats, kinds)
        k = p.index(max(p))
        for i in {i for f in feats for i, _ in f}:
            want = dict(feats[k]).get(i, 0) - sum(x * dict(f).get(i, 0) for x, f in zip(p, feats))
            up, down = list(w), list(w)
            up[i] += 1e-5
            down[i] -= 1e-5
            a, b = probabilities(up, feats, kinds)[k], probabilities(down, feats, kinds)[k]
            self.assertAlmostEqual((a - b) / 2e-5 / p[k], want, places=4)

    def run_program(self, *args):
        return subprocess.run(
            [sys.executable, "-X", "utf8", *map(str, args)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8"
        )

    def test_program_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            common = ["--games", 2, "--workers", 1, "--eval-every", 1, "--eval-games", 4, "--max-turns", 40]
            done = self.run_program("rl/train.py", "--iterations", 2, "--board", self.CONFIG["board"], "--out", out, *common)
            self.assertEqual(done.returncode, 0, done.stderr)
            with open(out / "train.csv", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["iteration"] for r in rows], ["1", "2"])
            self.assertLessEqual(set(NAMES), set(rows[0]))
            policy = json.loads((out / "policy.json").read_text(encoding="utf-8"))
            self.assertEqual(policy["board"], self.CONFIG["board"])
            self.assertIn(self.CONFIG["board"], (out / "strategy.md").read_text(encoding="utf-8"))
            self.assertTrue((out / "evaluation" / "games.csv").exists())

            again = Path(tmp) / "again"
            done = self.run_program("rl/train.py", "--iterations", 1, "--resume", out / "policy.json", "--out", again, *common)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads((again / "policy.json").read_text(encoding="utf-8"))["board"], self.CONFIG["board"])

            done = self.run_program(
                "rl/selfplay.py", "--games", 2, "--workers", 1, "--max-turns", 20, "--board", self.CONFIG["board"],
                "--fixed-placement", "--agents", out / "policy.json", "random", "random", "--out", Path(tmp) / "play",
            )  # fmt: skip
            self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
