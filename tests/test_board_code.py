"""盤コード（タイル・数字・港の配置を表す文字）のテスト"""

import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "catan")]

import board_code as bc
import catan_log
from catan_engine import build_map
from catan_log import Geometry
from play_catan import Room

# テストの対局を logs フォルダに混ぜない
catan_log.LOG_DIR = Path(tempfile.mkdtemp())


def layout(catan_map):
    geo = Geometry(catan_map)
    return [[t["r"], t["n"]] for t in geo.board()], {str(e): k for e, k in geo.ports.items()}


# このコードは、ずっとこの盤でなければならない（人に渡したコードが、別の盤になってしまうため）
CODE = "10BQ-8KW7-08PV-75VC-AMJN-C42Y"
BOARD = "wood5 wheat10 ore4 sheep10 sheep8 desert ore8 brick4 wood11 wood9 sheep11 ore12 sheep6 wheat2 wheat6 brick3 brick9 wheat3 wood5 / 1any 4any 18any 19brick 39wheat 50wood 62any 67sheep 70ore"


class TestBoardCode(unittest.TestCase):
    def test_code_always_means_the_same_board(self):
        tiles, ports = bc.decode(CODE)
        text = " ".join(f"{r}{n or ''}" for r, n in tiles) + " / " + " ".join(f"{e}{ports[e]}" for e in sorted(ports, key=int))
        self.assertEqual(text, BOARD)
        self.assertEqual(bc.encode(tiles, ports), CODE)

    def test_random_boards_come_back(self):
        rng, codes = random.Random(1), set()
        for _ in range(1000):
            tiles, ports = layout(build_map("BASE", rng=rng))
            code = bc.encode(tiles, ports)
            self.assertEqual(bc.decode(code), (tiles, ports))
            codes.add(code)
        self.assertEqual(len(codes), 1000)

    def test_first_and_last_numbers(self):
        for stock in (bc.TILES, bc.NUMBERS, bc.PORTS):
            for value in (0, 1, bc.ways(stock) - 1):
                self.assertEqual(bc.rank(bc.unrank(value, stock), stock), value)
        self.assertLess(bc.ways(bc.TILES) * bc.ways(bc.NUMBERS) * bc.ways(bc.PORTS), 32**bc.BODY)

    def test_loose_typing_is_fine(self):
        want = bc.decode(CODE)
        loose = CODE.lower().replace("-", " ").replace("0", "o").replace("1", "l")
        wide = "".join(chr(ord(c) + 0xFEE0) for c in CODE)
        for text in (CODE.replace("-", ""), loose, f"  {CODE}\n", wide):
            self.assertEqual(bc.decode(text), want)

    def test_every_single_typo_is_found(self):
        text = CODE.replace("-", "")
        for i, c in enumerate(text):
            for x in bc.LETTERS:
                if x != c:
                    with self.assertRaises(ValueError):
                        bc.decode(text[:i] + x + text[i + 1 :])
            if i and text[i - 1] != c:
                with self.assertRaises(ValueError):
                    bc.decode(text[: i - 1] + c + text[i - 1] + text[i + 1 :])

    def test_bad_input_is_refused(self):
        full = "1" + bc.digits(32**bc.BODY - 1, bc.BODY)  # 検査の文字は合うが、盤の数より大きい番号
        newer = "2" + bc.digits(5, bc.BODY)
        bad = [full + bc.digits(bc.number(full) % bc.PRIME, 3), newer + bc.digits(bc.number(newer) % bc.PRIME, 3)]
        for code in (*bad, None, 1, [], "", "1234", CODE + "0", CODE[:-1] + "U", "あ" * 24, "1" * 500):
            with self.assertRaises(ValueError, msg=str(code)):
                bc.read_board({"code": code})
        tiles, ports = bc.decode(CODE)
        for board in ("x", [], {}, {"tiles": tiles}, {"tiles": tiles[:18], "ports": ports}, {"tiles": [["wood", 3]] * 19, "ports": ports}):
            with self.assertRaises(ValueError, msg=str(board)):
                bc.read_board({"board": board})

    def test_board_with_ports_elsewhere_says_why(self):
        tiles, ports = bc.decode(CODE)
        moved = {("2" if e == "1" else e): kind for e, kind in ports.items()}
        with self.assertRaisesRegex(ValueError, "港の場所"):
            bc.read_board({"board": {"tiles": tiles, "ports": moved}})

    def test_games_can_be_repeated(self):
        room = Room()
        with room.lock:
            room.new({"seats": ["ai"] * 3})
            first = room.view(None, False)
            self.assertEqual(room.table.log.data["boardCode"], first["code"])
            for _ in range(3):  # 何度でも同じ盤になる
                board = bc.read_board({"code": first["code"]})
                room.new({"seats": ["ai"] * 4, "board": {"tiles": board["tiles"], "ports": board["ports"]}})
                view = room.view(None, False)
                self.assertEqual([view[k] for k in ("code", "tiles", "ports")], [first[k] for k in ("code", "tiles", "ports")])
                self.assertEqual(view["tiles"][view["robber"] - 1][2], "desert")
            room.new({"seats": ["ai"] * 3})
            self.assertNotEqual(room.view(None, False)["code"], first["code"])  # コードなしなら、またランダム


if __name__ == "__main__":
    unittest.main(verbosity=2)
