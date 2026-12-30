"""タイルの画像のテーマの読み込みのテスト"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "catan")]

import play_catan

TERRAIN = {"wood": "forests", "brick": "hills", "sheep": "pastures", "wheat": "fields", "ore": "mountains", "desert": "desert"}


class TestThemes(unittest.TestCase):
    def find(self, **folders):
        root = Path(tempfile.mkdtemp())
        for name, files in folders.items():
            (root / name).mkdir()
            for f in files:
                (root / name / f).write_bytes(b"x")
        with mock.patch.object(play_catan, "THEMES", root):
            return {k: {r: p.name for r, p in v.items()} for k, v in play_catan.find_themes().items()}

    def test_themes_in_the_repository_are_complete(self):
        themes = play_catan.find_themes()
        self.assertLessEqual({"tiles_1", "tiles_sunglasses"}, set(themes))
        for name in ("tiles_1", "tiles_sunglasses"):
            self.assertEqual({r: p.stem for r, p in themes[name].items()}, TERRAIN)

    def test_old_names_still_work(self):
        self.assertEqual(self.find(old=["wood.png", "ore.JPG", "desert.webp"]), {"old": {"wood": "wood.png", "ore": "ore.JPG", "desert": "desert.webp"}})

    def test_singular_names_work(self):
        self.assertEqual(self.find(one=["forest.png", "pasture.png"]), {"one": {"wood": "forest.png", "sheep": "pasture.png"}})

    def test_terrain_name_wins_over_old_name(self):
        self.assertEqual(self.find(both=["wood.png", "forests.png"]), {"both": {"wood": "forests.png"}})

    def test_other_files_are_ignored(self):
        self.assertEqual(self.find(a=["memo.txt", "forests.txt", "lake.png"], b=[]), {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
