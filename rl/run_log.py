"""対局の結果をファイルに残す

rl_logs/<日時>/
  games.csv      1局1行の結果（表計算ソフトで開ける）
  actions.jsonl  1局1行。seed と全部の手。catan_env.replay_steps で対局を再現できる
  summary.json   AIごとの勝率と平均点
  replays/       再生アプリの形式（catan-log/1）の記録
"""

import csv
import json
import math
from datetime import datetime
from pathlib import Path

LOG_ROOT = Path(__file__).resolve().parents[1] / "rl_logs"
SEATS = 4
PLAYS = ("settlements", "cities", "roads", "devs", "knights", "bank", "longest_road", "largest_army")
COLUMNS = ["game", "seed", "result", "winner", "winner_name", "turns", "steps", "offers", "counters", "trades", "board"] + [
    f"p{i}_{k}" for i in range(SEATS) for k in ("name", "vp", "offers", "counters", "trades") + PLAYS
]


def interval(wins, games):
    """勝率の95%信頼区間（ウィルソン）"""
    if not games:
        return [0.0, 1.0]
    z, p = 1.96, wins / games
    mid = p + z * z / (2 * games)
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return [round((mid + s * half) / (1 + z * z / games), 4) for s in (-1, 1)]


class RunLogger:
    def __init__(self, folder=None, actions=True):
        """folder: 書き込むフォルダ（省略すると rl_logs/<日時>）。actions=False なら actions.jsonl を書かない"""
        self.folder = Path(folder) if folder else self._new_folder()
        self.folder.mkdir(parents=True, exist_ok=True)
        if (self.folder / "games.csv").exists():
            raise FileExistsError(f"前の記録があります。別のフォルダを選んでください: {self.folder}")
        # utf-8-sig は、Excel で日本語の名前が文字化けしないようにするため
        self.csv_file = open(self.folder / "games.csv", "w", encoding="utf-8-sig", newline="")
        self.csv = csv.DictWriter(self.csv_file, COLUMNS)
        self.csv.writeheader()
        self.actions_file = open(self.folder / "actions.jsonl", "w", encoding="utf-8") if actions else None
        self.games = self.wins = self.turns = self.trades = 0
        self.agents = {}  # 名前 -> [座った回数, 勝ち, 得点の合計, 戦い方の数字の合計]

    @staticmethod
    def _new_folder():
        base = LOG_ROOT / f"{datetime.now():%Y%m%d_%H%M%S}"
        folder, k = base, 2
        while folder.exists():
            folder, k = base.with_name(f"{base.name}_{k}"), k + 1
        return folder

    def write(self, record):
        """1局分の結果（CatanEnv.record()）を書く"""
        self.games += 1
        record = dict(record)
        replay = record.pop("replay", None)
        w, names, trades = record["winner"], record["players"], sum(record["trades"]) // 2
        row = {
            "game": self.games,
            "seed": record["seed"],
            "result": record["result"],
            "winner": "" if w is None else w,
            "winner_name": "" if w is None else names[w],
            "turns": record["turns"],
            "steps": len(record["actions"]),
            "offers": sum(record["offers"]),
            "counters": sum(record["counters"]),
            "trades": trades,
            "board": record["board"],
        }
        for i, name in enumerate(names):
            row.update({f"p{i}_name": name, f"p{i}_vp": record["vps"][i]})
            row.update({f"p{i}_{k}": record[k][i] for k in ("offers", "counters", "trades")})
            row.update({f"p{i}_{k}": record["plays"][k][i] for k in PLAYS})
            a = self.agents.setdefault(name, [0, 0, 0, {k: 0 for k in PLAYS + ("trades",)}])
            a[0] += 1
            a[1] += i == w
            a[2] += record["vps"][i]
            for k in a[3]:
                a[3][k] += record["trades"][i] if k == "trades" else record["plays"][k][i]
        self.csv.writerow(row)
        self.csv_file.flush()
        if self.actions_file:
            self.actions_file.write(json.dumps({"game": self.games, **record}, ensure_ascii=False) + "\n")
            self.actions_file.flush()
        if replay:
            out = self.folder / "replays"
            out.mkdir(exist_ok=True)
            (out / f"game_{self.games:06d}.json").write_text(json.dumps(replay, ensure_ascii=False), encoding="utf-8")
        self.wins += w is not None
        self.turns += record["turns"]
        self.trades += trades

    def summary(self):
        n = max(1, self.games)
        return {
            "games": self.games,
            "finished": self.wins,
            "turn_limit": self.games - self.wins,
            "average_turns": round(self.turns / n, 1),
            "average_trades": round(self.trades / n, 2),
            "agents": {
                name: {
                    "seats": seats,
                    "wins": wins,
                    "win_rate": round(wins / seats, 4),
                    "win_rate_95": interval(wins, seats),
                    "average_vp": round(vp / seats, 2),
                    "average_plays": {k: round(x / seats, 2) for k, x in plays.items()},
                }
                for name, (seats, wins, vp, plays) in sorted(self.agents.items())
            },
        }

    def close(self):
        """まとめ（summary.json）を書いて終わる"""
        text = json.dumps(self.summary(), ensure_ascii=False, indent=2)
        (self.folder / "summary.json").write_text(text, encoding="utf-8")
        self.csv_file.close()
        if self.actions_file:
            self.actions_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
