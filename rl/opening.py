"""1つの盤で、初期配置（最初の開拓地2つと道2本）を学習する

py rl/opening.py --board 10HS-59SJ-VMST-0DWS-K0ZF-32QE

学習する席だけが negi と違う場所に置いてみて、残りの3人は negi が応じる。同じ盤では、置き方ごとに何度でも試せる。
よさは、対局を途中（horizon ターン）まで進めたときの、negi の評価関数による勝率の見込みで比べる。
最後まで打つより早く、サイコロの運の影響も小さい。ほんとうの勝率は、あとで最後まで対局して確かめる。
結果は rl_logs/<日時>/ に残る。
  opening.md     席ごとに選んだ場所と、negi 3人に対する勝率
  opening.json   学習したAI。selfplay.py の --agents に渡せる（--fixed-placement は付けない）
  trials.json    試した置き方と、1回ごとの見込み
  evaluation/    最後の力試しの対局の記録
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl.agents import OPENING_FORMAT, NegiAgent
from rl.catan_env import ACTIONS, CatanEnv, random_board, start_agents
from rl.run_log import RunLogger, interval
from rl.selfplay import play_game
from negibot2 import MapInfo, View
from negotiator import NegiTrader


class _Ranker(NegiTrader):
    """初期配置の候補を、よい順に残しておく negi"""

    def pick(self, results):
        self.ranked = [value for _, value in results]
        return results[0]


def arms(board, seat, firsts, seconds, players=4):
    """seat の置き方の候補。[初期配置の行動の番号のリスト, ...]。最初のものが、negi そのままの置き方"""
    env = CatanEnv(num_players=players, board=board)
    out = []
    for i in range(firsts):
        for j in range(seconds):
            env.reset(0)
            bots = [_Ranker(c) for c in env.state.colors]
            for b in bots:
                b.before(env.game)
            turn = 0
            while env.phase in ("settlement", "first_road"):
                bot, me, phase = bots[env.actor], env.actor, env.phase
                action = env.encode(bot.decide(env.game, env.game.playable_actions))
                if me == seat and phase == "settlement":
                    k, turn = (i, j)[turn], turn + 1
                    if k < len(bot.ranked):
                        action = next(a for a in env.legal_actions() if ACTIONS[a] == ("settlement", bot.ranked[k]))
                step = env._legal[action]
                for b in bots:
                    b.step(env.game, step)
                env.step(action)
            if env.actions not in out:
                out.append(list(env.actions))
    return out


def trial(job):
    """(盤コード, 席, 初期配置, seed, horizon) -> 席の勝率の見込み。終わっていれば 0 か 1"""
    board, seat, placement, seed, horizon = job
    env = CatanEnv(num_players=len(placement) // 4, board=board, placement=placement)
    agents = [NegiAgent() for _ in range(env.n)]
    env.reset(seed)
    start_agents(env, agents)
    info, values, turns = MapInfo(env.state.board.map), [], 0
    evaluate = agents[seat].bot.evaluate
    while not env.done and env.turns < horizon:
        env.step(agents[env.actor](env))
        if env.turns > turns and not env.done:
            turns = env.turns
            if turns > horizon - env.n:  # 最後の1周の平均をとる
                v = View.from_game(env.game, info, seat)
                v.tempo = [(i - env.turn) % env.n for i in range(env.n)]
                values.append(min(1.0, evaluate(v)))
    if env.done:
        return float(env.winner == seat)
    return sum(values) / len(values)


def book(seat, placement):
    """placement を、「ここまでの手 → 次の手」の形にする（seat が選んだ手だけ）"""
    return {",".join(map(str, placement[:k])): a for k, a in enumerate(placement) if _who(placement, k) == seat}


def _who(placement, k):
    """k 番目の手を打つ席"""
    n = len(placement) // 4
    return (list(range(n)) + list(range(n - 1, -1, -1)))[k // 2]


def spots(seat, placement):
    """seat が置いた頂点の番号"""
    return [ACTIONS[a][1] for k, a in enumerate(placement) if k % 2 == 0 and _who(placement, k) == seat]


def mean(xs):
    """(平均, 標準誤差)"""
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1) / len(xs))


def choose(results, sure=1.0):
    """results[0] は negi の置き方。差が誤差の sure 倍より大きいものだけを、代わりに選ぶ"""
    base, e0 = mean(results[0])
    best, gain = 0, 0.0
    for k, xs in results.items():
        m, e = mean(xs)
        if k and m - base > max(gain, sure * math.hypot(e, e0)):
            best, gain = k, m - base
    return best


def main():
    ap = argparse.ArgumentParser(description="1つの盤で、初期配置を学習する")
    ap.add_argument("--board", help="盤コード。省略すると、くじで作った1つの盤")
    ap.add_argument("--players", type=int, choices=(3, 4), default=4)
    ap.add_argument("--firsts", type=int, default=5, help="1つ目の開拓地の候補の数")
    ap.add_argument("--seconds", type=int, default=3, help="2つ目の開拓地の候補の数")
    ap.add_argument("--tries", type=int, default=12, help="最初に、候補ごとに試す回数")
    ap.add_argument("--keep", type=int, default=6, help="くわしく試す候補の数（席ごと）")
    ap.add_argument("--more", type=int, default=40, help="残した候補を、さらに試す回数")
    ap.add_argument("--horizon", type=int, default=32, help="何ターン目まで進めて比べるか")
    ap.add_argument("--eval-games", type=int, default=400, help="最後の力試しの対局数")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="同時に動かす数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="書き込むフォルダ")
    args = ap.parse_args()
    if min(args.firsts, args.seconds, args.tries, args.keep, args.workers, args.eval_games) < 1 or args.more < 2:
        ap.error("回数は1以上、--more は2以上にしてください")
    if args.horizon < args.players:
        ap.error("--horizon は、人数以上にしてください")
    board = CatanEnv(num_players=args.players, board=args.board or random_board()).board
    folder = Path(args.out) if args.out else RunLogger._new_folder()
    if (folder / "opening.json").exists():
        ap.error(f"前の記録があります。別のフォルダを選んでください: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    print(f"盤コード: {board}\n記録: {folder}", flush=True)
    started, seats = time.perf_counter(), range(args.players)
    minutes = lambda: f"{(time.perf_counter() - started) / 60:.1f}分"

    with ProcessPoolExecutor(args.workers) as pool:
        plans = [arms(board, s, args.firsts, args.seconds, args.players) for s in seats]

        def run(which, seeds):
            """席ごとの候補の番号 which を試す。[{候補の番号: [見込み, ...]}, ...]"""
            jobs = [(s, k, x) for s in seats for k in which[s] for x in seeds]
            values = pool.map(trial, [(board, s, plans[s][k], x, args.horizon) for s, k, x in jobs])
            out = [{k: [] for k in which[s]} for s in seats]
            for (s, k, _), v in zip(jobs, values):
                out[s][k].append(v)
            return out

        first = run([range(len(p)) for p in plans], range(args.seed, args.seed + args.tries))
        print(f"候補を{args.tries}回ずつ試しました（{minutes()}）", flush=True)
        kept = [[0] + sorted(list(f)[1:], key=lambda k: -mean(f[k])[0])[: args.keep] for f in first]
        # まぐれで残った候補を選ばないように、選ぶときは2回目の結果だけを使う
        second = run(kept, range(args.seed + args.tries, args.seed + args.tries + args.more))
        picks = [choose(r) for r in second]
        print(f"残した候補を{args.more}回ずつ試しました（{minutes()}）", flush=True)
        (folder / "trials.json").write_text(json.dumps({"plans": plans, "first": first, "second": second}), encoding="utf-8")

        moves = {}
        for s in seats:
            if picks[s]:
                moves |= book(s, plans[s][picks[s]])
        path = folder / "opening.json"
        path.write_text(json.dumps({"format": OPENING_FORMAT, "board": board, "players": args.players, "moves": moves}, indent=2), encoding="utf-8")

        print("力試しをしています", flush=True)
        play = partial(play_game, names=[str(path)] + ["negi"] * (args.players - 1), seed=args.seed + 10**9, config={"board": board}, replay_every=0)
        games, wins = [0] * args.players, [0] * args.players
        with RunLogger(folder / "evaluation") as log:
            for r in pool.map(play, range(args.eval_games)):
                seat = next(i for i, name in enumerate(r["players"]) if name != "negi")
                games[seat] += 1
                wins[seat] += r["winner"] == seat
                log.write(r)

    rate, (low, high) = sum(wins) / sum(games), interval(sum(wins), sum(games))
    lines = [
        "# 学習した初期配置", "", f"- 盤コード: {board}",
        f"- 学習したAI 1人 対 negi {args.players - 1}人で{sum(games)}局: 勝率 {rate:.1%}"
        f"（95%信頼区間 {low:.1%}〜{high:.1%}、互角なら {1 / args.players:.0%}）",
        "", "見込みは、途中まで進めた対局での推定です。場所は頂点の番号です。", "",
        "| 席 | negi の場所 | 見込み | 選んだ場所 | 見込み | 力試しの勝ち |", "|---|---|---|---|---|---|",
    ]  # fmt: skip
    for s in seats:
        k = picks[s]
        lines.append(
            f"| {s + 1}番目 | {spots(s, plans[s][0])} | {mean(second[s][0])[0]:.0%} | {spots(s, plans[s][k]) if k else 'negi と同じ'} "
            f"| {mean(second[s][k])[0]:.0%} | {wins[s]}/{games[s]} |"
        )
    (folder / "opening.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[2:4]) + f"\nまとめ: {folder / 'opening.md'}（{minutes()}）")


if __name__ == "__main__":
    main()
