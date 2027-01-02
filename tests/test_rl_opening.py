"""初期配置の学習（rl/opening.py）のテスト"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl.agents import OPENING_FORMAT, NegiAgent, OpeningAgent, make_agent
from rl.catan_env import CatanEnv, random_board, start_agents
from rl.opening import arms, book, choose, spots, trial

BOARD = "10HS-59SJ-VMST-0DWS-K0ZF-32QE"


def place(agent, seat, players=4, board=BOARD):
    """seat だけが agent の対局を、初期配置の終わりまで進める"""
    env = CatanEnv(num_players=players, board=board)
    env.reset(3)
    agents = [agent if i == seat else NegiAgent() for i in range(players)]
    start_agents(env, agents)
    while env.phase in ("settlement", "first_road"):
        env.step(agents[env.actor](env))
    return env.actions


class TestOpening(unittest.TestCase):
    def test_first_arm_is_negi_and_arms_differ(self):
        env = CatanEnv(board=BOARD, placement="auto")
        env.reset(0)
        for seat in (0, 2):
            plans = arms(BOARD, seat, 2, 2)
            self.assertEqual(plans[0], env.placed)
            self.assertEqual(len({tuple(spots(seat, p)) for p in plans}), len(plans))
            self.assertGreater(len(plans), 1)

    def test_agent_places_as_learned(self):
        for players in (3, 4):
            seat = players - 1
            plan = arms(BOARD, seat, 2, 1, players)[1]
            data = {"format": OPENING_FORMAT, "board": BOARD, "players": players, "moves": book(seat, plan)}
            self.assertEqual(len(data["moves"]), 4)
            self.assertEqual(place(OpeningAgent(data), seat, players), plan)
            # 覚えのない席では、negi と同じに置く
            self.assertEqual(place(OpeningAgent(data), 0, players), arms(BOARD, 0, 1, 1, players)[0])

    def test_other_board_is_refused(self):
        data = {"format": OPENING_FORMAT, "board": BOARD, "players": 4, "moves": {}}
        with self.assertRaises(ValueError):
            place(OpeningAgent(data), 0, board=random_board(2))
        with self.assertRaises(ValueError):
            place(OpeningAgent(data), 0, players=3)

    def test_choose_needs_a_clear_gain(self):
        self.assertEqual(choose({0: [0.2, 0.3] * 10, 1: [0.21, 0.3] * 10}), 0)
        self.assertEqual(choose({0: [0.2, 0.3] * 10, 1: [0.4, 0.5] * 10, 2: [0.3, 0.4] * 10}), 1)

    def test_trial_is_a_chance(self):
        plan = arms(BOARD, 1, 1, 1)[0]
        value = trial((BOARD, 1, plan, 5, 4))
        self.assertTrue(0 < value < 1)
        self.assertEqual(value, trial((BOARD, 1, plan, 5, 4)))

    def test_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            command = "--board {} --players 3 --firsts 2 --seconds 1 --tries 1 --keep 1 --more 2 --horizon 3 --eval-games 3 --workers 3 --out {}"
            subprocess.run([sys.executable, str(ROOT / "rl/opening.py"), *command.format(BOARD, "@").replace("@", str(out)).split(" ")], check=True, capture_output=True)
            self.assertIn("勝率", (out / "opening.md").read_text(encoding="utf-8"))
            self.assertEqual(json.loads((out / "opening.json").read_text(encoding="utf-8"))["board"], BOARD)
            self.assertIsInstance(make_agent(str(out / "opening.json")), OpeningAgent)


if __name__ == "__main__":
    unittest.main(verbosity=2)
