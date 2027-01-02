"""同じ盤で何度も対局して、「戦い方」を学習する

py rl/train.py --minutes 5
py rl/train.py --minutes 30 --board 10HS-59SJ-VMST-0DWS-K0ZF-32QE

全員が同じ方針で自己対戦し、勝ちにつながった手を選びやすくする（方策勾配法。基準は得点や生産力から見積もる）。
結果は rl_logs/<日時>/ に残る。
  strategy.md     身についた戦い方のまとめ
  policy.json     学習した重み。selfplay.py の --agents や --resume に渡せる
  train.csv       学習の経過
  checkpoints/    途中の重み
  evaluation/     最後の力試し（games.csv などの対局の記録）
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl.catan_env import CatanEnv, random_board
from rl.policy import (
    FEATURES, NAMES, N, PolicyAgent, board_info, candidates, load_policy, probabilities, save_policy,
)  # fmt: skip
from rl.run_log import RunLogger, interval

N_STATE = 14  # 局面の見積もりに使う数
LAMBDA = 0.97
PLAY_NAMES = {
    "settlements": "置いた開拓地",
    "cities": "都市",
    "roads": "道",
    "devs": "買った発展カード",
    "knights": "使った騎士",
    "bank": "銀行・港との交換",
    "trades": "成立した交渉",
    "longest_road": "最長交易路を持って終えた割合",
    "largest_army": "最大騎士力を持って終えた割合",
}

_envs = {}


def get_env(config):
    """同じ設定の環境を使い回す（初期配置を毎回考え直さないため）"""
    key = json.dumps(config, sort_keys=True)
    if key not in _envs:
        _envs[key] = CatanEnv(**config)
    return _envs[key]


# ============================================================ 学習
def state_features(env, me):
    """me から見た局面のよさを見積もるための数（見える情報だけ）"""
    s, ps, n = env.state, env.state.player_state, env.n
    pips = board_info(s.board.map).pips
    income = [
        sum(pips[x] for x in b["SETTLEMENT"]) + 2 * sum(pips[x] for x in b["CITY"])
        for b in (s.buildings_by_color[c] for c in s.colors)
    ]
    others = [q for q in range(n) if q != me]
    seat = [0.0] * 4
    seat[me] = 1.0
    return [
        *seat,
        ps[f"P{me}_ACTUAL_VICTORY_POINTS"] / 10,
        max(ps[f"P{q}_VICTORY_POINTS"] for q in others) / 10,
        sum(ps[f"P{q}_VICTORY_POINTS"] for q in others) / (10 * len(others)),
        income[me] / 40,
        max(income[q] for q in others) / 40,
        min(sum(env.table.hand(me)), 10) / 10,
        ps[f"P{me}_KNIGHT_IN_HAND"] / 3,
        ps[f"P{me}_LONGEST_ROAD_LENGTH"] / 10,
        ps[f"P{me}_PLAYED_KNIGHT"] / 5,
        float(env.turn == me),
    ]


def learn_games(job, config):
    """job = (重み, 見積もりの重み, エントロピーの係数, 得点の報酬, seed のリスト)。自己対戦して、重みの直し方の合計を返す"""
    weights, value_w, entropy_c, vp_reward, seeds = job
    env = get_env({**config, "vp_reward": vp_reward})
    grad, bonus, value_grad = [0.0] * N, [0.0] * N, [0.0] * N_STATE
    out = {"steps": 0, "adv2": 0.0, "turns": 0, "wins": 0, "trades": 0, "entropy": 0.0}
    for seed in seeds:
        rng = random.Random(f"train-{seed}")
        env.reset(seed)
        paths = [[] for _ in range(env.n)]  # 席ごとの [手の特徴の差, 局面, 見積もり, そのあとの報酬]
        while not env.done:
            legal = env.legal_actions()
            me = env.actor
            action = legal[0]
            if len(legal) > 1:
                ids, feats, kinds = candidates(env)
                action = ids[0]
                if len(ids) > 1:
                    p = probabilities(weights, feats, kinds)
                    k = rng.choices(range(len(ids)), p)[0]
                    action = ids[k]
                    diff, logs = {}, [math.log(max(x, 1e-12)) for x in p]
                    h = -sum(x * y for x, y in zip(p, logs))
                    for f, x, y in zip(feats, p, logs):
                        for i, v in f:
                            diff[i] = diff.get(i, 0.0) - x * v
                            bonus[i] -= x * (y + h) * v  # エントロピーを増やす向き
                    for i, v in feats[k]:
                        diff[i] = diff.get(i, 0.0) + v
                    st = state_features(env, me)
                    paths[me].append([diff, st, sum(a * b for a, b in zip(value_w, st)), 0.0])
                    out["entropy"] += h
            _, rewards, *_ = env.step(action)
            for path, r in zip(paths, rewards):
                if r and path:
                    path[-1][3] += r
        for path in paths:
            adv = after = 0.0
            for diff, st, v, r in reversed(path):
                adv = r + after - v + LAMBDA * adv
                after = v
                out["adv2"] += adv * adv
                for i, x in diff.items():
                    grad[i] += adv * x
                for i, x in enumerate(st):
                    value_grad[i] += adv * x
            out["steps"] += len(path)
        out["turns"] += env.turns
        out["wins"] += env.terminated
        out["trades"] += sum(env.stats["trades"]) // 2
    out.update(grad=grad, bonus=[entropy_c * b for b in bonus], value_grad=value_grad)
    return out


class Adam:
    def __init__(self, size, rate):
        self.rate, self.t = rate, 0
        self.m, self.v = [0.0] * size, [0.0] * size

    def step(self, weights, grad):
        """grad の向きに重みを動かす"""
        self.t += 1
        for i, g in enumerate(grad):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.99 * self.v[i] + 0.01 * g * g
            m, v = self.m[i] / (1 - 0.9**self.t), self.v[i] / (1 - 0.99**self.t)
            weights[i] += self.rate * m / (math.sqrt(v) + 1e-8)


# ============================================================ 力試し
def eval_game(g, seed, config, hero, rivals, names, replay_every=0):
    """hero 1人と rivals 3人（3人戦なら2人）で1局。席は1局ごとにずらし、同じサイコロの種を人数分ずつ使う"""
    env = get_env(config)
    n = env.n
    seat = g % n
    agents = [
        PolicyAgent(hero if i == seat else rivals, f"eval-{seed}-{g}-{i}", names[0] if i == seat else names[1])
        for i in range(n)
    ]
    env.reset(seed + g // n, [a.name for a in agents], replay=bool(replay_every) and g % replay_every == 0)
    while not env.done:
        env.step(agents[env.actor](env))
    return env.record()


def evaluate(run, games, seed, config, hero, rivals, names, log=None, replay_every=0):
    """hero の勝率と、その95%信頼区間"""
    play = partial(
        eval_game, seed=seed, config=config, hero=hero, rivals=rivals, names=names, replay_every=replay_every
    )
    wins = 0
    for record in run(play, range(games)):
        w = record["winner"]
        wins += w is not None and record["players"][w] == names[0]
        if log:
            log.write(record)
    return wins / games, interval(wins, games)


# ============================================================ まとめ
def strategy_text(info, start, weights, results, summary):
    """身についた戦い方を、読める文にする"""
    fair = 1 / info["num_players"]
    lines = ["# 学習した戦い方", ""]
    lines += [
        f"- 盤コード: {info['board'] or '対局ごとに違う盤'}",
        f"- 初期配置: {'NegiBot2 が置いた場所で固定' if info['placement'] else '学習するAIが自分で選ぶ'}",
        f"- 学習した対局: {info['games']}局（{info['minutes']:.1f}分）",
        "",
        "## 強さ",
        "",
        f"学習したAI 1人と、相手 {info['num_players'] - 1}人の対局です。席は順に入れ替えています。互角なら {fair:.0%} です。",
        "",
        "| 相手 | 勝率 | 95%信頼区間 |",
        "|---|---|---|",
    ]
    for name, (rate, (low, high)) in results.items():
        lines.append(f"| {name} | {rate:.1%} | {low:.1%}〜{high:.1%} |")
    if summary:
        hero, rival = (summary["agents"][k]["average_plays"] for k in ("learned", "start"))
        lines += ["", "## 打ち方の違い（学習前のAIとの対局での、1局の平均）", "", "| | 学習したAI | 学習前のAI |", "|---|---|---|"]
        for k, label in PLAY_NAMES.items():
            lines.append(f"| {label} | {hero[k]:.2f} | {rival[k]:.2f} |")
    lines += [
        "",
        "## 身についた好み",
        "",
        "数字が大きいほど、その手を選びやすくなります。マイナスは避けるという意味です。かっこの中は、学習で変わった分です。",
        "特徴どうしは足し合わせて使うので、1つの数字だけで良し悪しは決まりません。",
        "",
        "| 特徴 | 重み |",
        "|---|---|",
    ]
    order = sorted(range(N), key=lambda i: -weights[i])
    lines += [f"| {FEATURES[i][1]} | {weights[i]:+.2f}（{weights[i] - start[i]:+.2f}） |" for i in order]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="同じ盤で何度も対局して、戦い方を学習する")
    ap.add_argument("--minutes", type=float, default=5, help="学習する時間（力試しの時間は別）")
    ap.add_argument("--iterations", type=int, help="重みを直す回数。書くと --minutes の代わりに使う")
    ap.add_argument("--board", help="盤コード。省略すると、くじで作った1つの盤を使い続ける。random なら対局ごとに違う盤")
    ap.add_argument("--learn-placement", action="store_true", help="初期配置も学習する（省略すると NegiBot2 の配置で固定）")
    ap.add_argument("--players", type=int, choices=(3, 4), default=4)
    ap.add_argument("--games", type=int, default=24, help="重みを1回直すのに使う対局数")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="同時に動かす数")
    ap.add_argument("--rate", type=float, default=0.05, help="重みを1回に動かす大きさ")
    ap.add_argument("--entropy", type=float, default=0.005, help="いろいろな手を試す強さ")
    ap.add_argument("--vp-reward", type=float, default=0.05, help="得点1点ごとの報酬（勝ちは1）")
    ap.add_argument("--eval-every", type=int, default=20, help="この回数ごとに、途中の力試しをする")
    ap.add_argument("--eval-games", type=int, default=200, help="最後の力試しの対局数（相手ごと）")
    ap.add_argument("--max-turns", type=int, default=500)
    ap.add_argument("--no-trade", action="store_true", help="交渉なし")
    ap.add_argument("--early-dev", action="store_true")
    ap.add_argument("--free-knights", action="store_true")
    ap.add_argument("--resume", help="続きから学習する policy.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="書き込むフォルダ")
    args = ap.parse_args()
    if min(args.games, args.workers, args.eval_every, args.eval_games) < 1 or args.minutes <= 0:
        ap.error("回数と時間は1以上にしてください")

    start, resumed = [0.0] * N, {}
    if args.resume:
        start, resumed = load_policy(args.resume)
    board = args.board or resumed.get("board") or random_board()
    board = None if board == "random" else board
    config = {
        "num_players": args.players,
        "negotiation": not args.no_trade,
        "max_turns": args.max_turns,
        "early_dev": args.early_dev,
        "free_knights": args.free_knights,
        "board": board,
        "placement": None if args.learn_placement else "auto",
    }
    board = config["board"] = CatanEnv(**config).board  # 盤コードを確かめ、書き方をそろえる

    folder = Path(args.out) if args.out else RunLogger._new_folder()
    if (folder / "train.csv").exists():
        ap.error(f"前の記録があります。別のフォルダを選んでください: {folder}")
    (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({**vars(args), **config}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"盤コード: {board or '対局ごとに違う盤'}\n記録: {folder}", flush=True)

    weights, value_w = list(start), [0.0] * N_STATE
    actor, critic = Adam(N, args.rate), Adam(N_STATE, 0.02)
    previous, scale, games, trained = list(start), None, 0, 0.0
    columns = ["iteration", "games", "minutes", "average_turns", "average_trades", "finished", "entropy", "vs_start", "vs_previous"]
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    run = pool.map if pool else map
    try:
        with open(folder / "train.csv", "w", encoding="utf-8-sig", newline="") as f:
            table = csv.writer(f)
            table.writerow(columns + list(NAMES))
            it = 0
            while it < args.iterations if args.iterations else trained < args.minutes * 60:
                it += 1
                clock = time.perf_counter()
                seeds = [args.seed * 1_000_000 + games + k for k in range(args.games)]
                parts = min(args.workers, args.games)
                jobs = [(weights, value_w, args.entropy, args.vp_reward, seeds[k::parts]) for k in range(parts)]
                outs = list(run(partial(learn_games, config=config), jobs))
                total = {k: sum(o[k] for o in outs) for k in ("steps", "adv2", "turns", "wins", "trades", "entropy")}
                steps = max(1, total["steps"])
                size = math.sqrt(total["adv2"] / steps)
                scale = size if scale is None else 0.9 * scale + 0.1 * size
                scale = max(scale, 1e-3)
                actor.step(weights, [sum(o["grad"][i] / scale + o["bonus"][i] for o in outs) / steps for i in range(N)])
                critic.step(value_w, [sum(o["value_grad"][i] for o in outs) / steps for i in range(N_STATE)])
                games += args.games
                trained += time.perf_counter() - clock

                rates = ["", ""]
                if it % args.eval_every == 0:
                    check = max(args.players, args.eval_games // 4)
                    for k, rival in enumerate((start, previous)):
                        rates[k] = evaluate(run, check, 10**9 + it * 1000, config, weights, rival, ("a", "b"))[0]
                    previous = list(weights)
                    save_policy(folder / "checkpoints" / f"policy_{it:05d}.json", weights, board=board, iteration=it)
                    print(
                        f"{it}回目 {games}局 {trained / 60:.1f}分  平均{total['turns'] / args.games:.0f}ターン  "
                        f"学習前に勝率{rates[0]:.0%}、{args.eval_every}回前に{rates[1]:.0%}",
                        flush=True,
                    )
                row = [it, games, round(trained / 60, 2), total["turns"] / args.games, total["trades"] / args.games]
                row += [total["wins"] / args.games, total["entropy"] / steps, *rates]
                table.writerow([round(x, 4) if isinstance(x, float) else x for x in row + weights])
                f.flush()

        save_policy(folder / "policy.json", weights, board=board, iteration=it, games=games)
        print("力試しをしています", flush=True)
        results = {}
        with RunLogger(folder / "evaluation") as log:
            results["学習前のAI"] = evaluate(
                run, args.eval_games, 2 * 10**9, config, weights, start, ("learned", "start"), log, args.eval_games // 4 or 1
            )
            summary = log.summary()
        middle = folder / "checkpoints" / f"policy_{it // args.eval_every // 2 * args.eval_every:05d}.json"
        if middle.exists():
            results["学習の途中（半分ごろ）のAI"] = evaluate(
                run, args.eval_games, 3 * 10**9, config, weights, load_policy(middle)[0], ("learned", "middle")
            )
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    info = {"board": board, "placement": config["placement"], "games": games, "minutes": trained / 60, "num_players": args.players}
    (folder / "strategy.md").write_text(strategy_text(info, start, weights, results, summary), encoding="utf-8")
    for name, (rate, (low, high)) in results.items():
        print(f"{name}との勝率: {rate:.1%}（95%信頼区間 {low:.1%}〜{high:.1%}、互角なら{1 / args.players:.0%}）")
    print(f"まとめ: {folder / 'strategy.md'}")


if __name__ == "__main__":
    main()
