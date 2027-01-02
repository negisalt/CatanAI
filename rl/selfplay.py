"""AIどうしをまとめて対戦させ、結果を rl_logs に残す

py rl/selfplay.py --games 100 --agents negi random random random
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl.agents import AGENTS, make_agent
from rl.catan_env import CatanEnv, start_agents
from rl.run_log import RunLogger


def play_game(g, names, seed, config, replay_every):
    """g 局目を最後まで進めて、結果を返す。席は1局ごとに1つずつずらす"""
    k = g % len(names)
    names = names[k:] + names[:k]
    env = CatanEnv(num_players=len(names), **config)
    agents = [make_agent(name, f"{seed}-{g}-{i}") for i, name in enumerate(names)]
    env.reset(seed + g, [a.name for a in agents], replay=bool(replay_every) and g % replay_every == 0)
    start_agents(env, agents)
    while not env.done:
        env.step(agents[env.actor](env))
    return env.record()


def main():
    ap = argparse.ArgumentParser(description="AIどうしをまとめて対戦させる")
    ap.add_argument("--games", type=int, default=20, help="対局数")
    ap.add_argument("--agents", nargs="+", default=["negi", "random", "random", "random"], help=f"3人か4人分。{'・'.join(AGENTS)} か、学習した policy.json の場所")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="同時に動かす数")
    ap.add_argument("--max-turns", type=int, default=500)
    ap.add_argument("--max-offers", type=int, default=2, help="1ターンに提案できる回数")
    ap.add_argument("--no-trade", action="store_true", help="交渉なし")
    ap.add_argument("--no-counter", action="store_true", help="逆提案なし")
    ap.add_argument("--early-dev", action="store_true", help="サイコロを振る前にも発展カードを使える")
    ap.add_argument("--free-knights", action="store_true", help="騎士を1ターンに何枚でも使える")
    ap.add_argument("--board", help="盤コード。書くと、いつもその盤で対局する")
    ap.add_argument("--fixed-placement", action="store_true", help="初期配置は NegiBot2 に任せる（盤が同じなら、いつも同じ場所）")
    ap.add_argument("--replay-every", type=int, default=0, help="この対局数ごとに、再生アプリの記録も残す")
    ap.add_argument("--out", help="書き込むフォルダ")
    args = ap.parse_args()
    if len(args.agents) not in (3, 4):
        ap.error("--agents は3人か4人分を書いてください")
    for name in args.agents:
        try:
            make_agent(name)
        except (OSError, ValueError) as error:
            ap.error(f"--agents の {name} を使えません: {error}")
    if args.games < 1 or args.workers < 1:
        ap.error("--games と --workers は1以上にしてください")

    config = {
        "negotiation": not args.no_trade,
        "counter_offers": not args.no_counter,
        "max_turns": args.max_turns,
        "max_offers": args.max_offers,
        "early_dev": args.early_dev,
        "free_knights": args.free_knights,
        "board": args.board,
        "placement": "auto" if args.fixed_placement else None,
    }
    play = partial(play_game, names=args.agents, seed=args.seed, config=config, replay_every=args.replay_every)
    started = time.perf_counter()
    with RunLogger(args.out) as log:
        if args.workers == 1:
            for g in range(args.games):
                log.write(play(g))
        else:
            with ProcessPoolExecutor(min(args.workers, args.games)) as pool:
                for record in pool.map(play, range(args.games)):
                    log.write(record)
        print(json.dumps(log.summary(), ensure_ascii=False, indent=2))
    print(f"{time.perf_counter() - started:.1f}秒  記録: {log.folder}")


if __name__ == "__main__":
    main()
