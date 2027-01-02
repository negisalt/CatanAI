# 強化学習用のカタン環境

画面なしで、交渉ありのカタンを速く回すための環境です。ルールの処理は対局の画面と同じもの（`catan` フォルダ）を使います。
Python に最初から入っているものだけで動きます。PyTorch などは、学習する側で好きなものを使ってください。

## すぐ試す

`play_catan.py` があるフォルダで実行します。

```powershell
py rl/selfplay.py --games 100 --agents random random random random
```

`negi` は、対局の画面と同じAI（NegiBot2 の交渉あり）です。強いかわりに遅く、4人とも `negi` だと1局に10〜30秒ほどかかります。

```powershell
py rl/selfplay.py --games 8 --agents negi random random random --replay-every 4
```

交渉なしは `--no-trade`、逆提案なしは `--no-counter`、ほかの設定は `--help` で見られます。

## 同じ盤で「戦い方」を学習する

次のコマンドだけで、学習から力試し、まとめまで進みます。

```powershell
py rl/train.py --minutes 5
```

くじで作った1つの盤を最後まで使い続けます。盤を選ぶときは、対局の画面でコピーした「盤コード」を渡します。

```powershell
py rl/train.py --minutes 30 --board 10HS-59SJ-VMST-0DWS-K0ZF-32QE
```

- **盤と初期配置は毎回同じで、サイコロと発展カードの山は毎回変わります。** 初期配置は NegiBot2 が全員分を決めるので、置いたあとの戦い方だけを学べます。
- 全員が同じAIで自己対戦し、勝ちにつながった手を選びやすくします。
- AIは「都市にする」「最長交易路を取る」「得点の高い相手から奪う」など36個の特徴に、それぞれ重みを付けて手を選びます。重みを見れば、どんな戦い方になったかがわかります。
- できるのは、この36個の組み合わせで表せる戦い方までです。何手も先を読むことはしません。特徴は `policy.py` で足せます。

結果は `rl_logs/<日時>` に残ります。**まず `strategy.md` を見てください。**

| 名前 | 中身 |
|---|---|
| `strategy.md` | 強さ、学習前との打ち方の違い、身についた好み |
| `policy.json` | 学習した重み |
| `train.csv` | 学習の経過。途中の勝率と、重みの変わり方 |
| `checkpoints` | 途中の重み |
| `evaluation` | 最後の力試しの対局の記録 |
| `config.json` | 学習の設定 |

よく使う設定です。ほかは `--help` で見られます。

| 書き方 | 意味 |
|---|---|
| `--resume rl_logs/<日時>/policy.json` | 続きから、同じ盤で学習する |
| `--learn-placement` | 初期配置もAIに選ばせて学習する |
| `--board random` | 対局ごとに違う盤で、どの盤でも通じる戦い方を学習する |
| `--no-trade` | 交渉なしで学習する |
| `--workers 4` | 同時に動かす数。パソコンが重いときは減らす |

学習したAIは、ほかのAIと対戦させられます。

```powershell
py rl/selfplay.py --games 20 --agents rl_logs/<日時>/policy.json negi negi negi --board <盤コード> --fixed-placement
```

## 同じ盤で「最初に置く場所」を学習する

`negi` が、その盤のどこに最初の開拓地と道を置けばよいかを学習します。そのあとの打ち方は `negi` と同じです。

```powershell
py rl/opening.py --board 10HS-59SJ-VMST-0DWS-K0ZF-32QE
```

- 席ごとに、いろいろな置き方を何度も試し、はっきり良いものがあれば `negi` の置き方と入れ替えます。
- 最後に、学習したAI 1人と `negi` 3人で対局し、勝率を確かめます。全部で1〜2時間ほどかかります。
- **学習した場所が使えるのは、その盤だけです。** ほかの3人が学習中と違う場所に置いたときは、`negi` と同じに置きます。

結果は `rl_logs/<日時>/opening.md` に残ります。学習したAIは、ほかのAIと対戦させられます（`--fixed-placement` は付けません）。

```powershell
py rl/selfplay.py --games 20 --agents rl_logs/<日時>/opening.json negi negi negi --board <盤コード>
```

### この盤で学習したAI（learned）

`learned` は、対局の画面の「この盤で学習したAI」です。`negi` の先読みと交渉はそのままに、局面の良し悪しの見積もりだけを、1つの盤で学習し直しています。
最初に置く場所は `negi` と同じで、ほかの人がどこに置いても使えます。

```powershell
py rl/selfplay.py --games 20 --agents learned negi negi negi --board 10HS-59SJ-VMST-0DWS-K0ZF-32QE
```

- 使えるのは、`catan/boards` に重みのファイルがある盤の4人戦だけです。
- `negi` 3人との対局（交渉あり）での勝率は、31.2%（600局、95%信頼区間 27.6〜35.0%。相手の1人は、毎回ちがう場所に初期配置）。互角なら25%です。
- 重みは、別に作った高速シミュレータで学習しました。そのプログラムはこのフォルダに入っていません。

### 自分の学習プログラムで盤を固定する

`CatanEnv` と `SingleAgentEnv` の両方で使えます。

```python
from rl.catan_env import CatanEnv, random_board

code = random_board()                              # 盤コード。画面でコピーしたものでもよい
env = CatanEnv(board=code, placement="auto")       # placement を書かなければ、初期配置も自分で選ぶ
obs = env.reset(seed=0)                            # seed で変わるのは、サイコロと発展カードの山だけ
```

## 1つの席だけを学習させる

`SingleAgentEnv` は、ほかの席を決まった相手に任せます。使い方は Gymnasium の環境と同じ形です（Gymnasium は不要）。

```python
import random
from rl.agents import RandomAgent
from rl.catan_env import N_ACTIONS, OBS_SIZE, SingleAgentEnv
from rl.run_log import RunLogger

with RunLogger() as log:                      # rl_logs/<日時> に記録する
    env = SingleAgentEnv([RandomAgent() for _ in range(3)], logger=log)
    for episode in range(10):
        obs, info = env.reset(seed=episode)   # obs は OBS_SIZE 個の小数
        done = False
        while not done:
            action = random.choice(env.legal_actions())  # ここを自分のAIにする
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
```

## 全員を学習させる（自己対戦）

`CatanEnv` は、全員の番を1つずつ順に進めます。いま決める席は `env.actor` です。

```python
import random
from rl.catan_env import CatanEnv

env = CatanEnv(num_players=4)
obs = env.reset(seed=0)
while not env.done:
    action = random.choice(env.legal_actions())  # env.actor の席の手
    obs, rewards, terminated, truncated, info = env.step(action)  # rewards は全員分
```

**`obs` は、次に決める席から見た観測です。** 同じ席の前の観測とつなげて学習するときは、`env.actor` ごとに分けてください。

## 決まり

| | 内容 |
|---|---|
| 行動 | 0〜546 の番号。`ACTIONS[番号]` か `action_text(番号)` で中身がわかる。できない行動は `action_mask()` で消す |
| 観測 | 1396 個の小数。`OBS_LAYOUT` に中身の位置がある。席は、見る人を0として手番の順に数える |
| 報酬 | 勝つと +1、負けると −1/(人数−1)、打ち切りは 0。`vp_reward` を足すと、得点の増減も報酬になる |
| 打ち切り | `max_turns`（全員の番を合わせて 500 ターン） |

観測に入るのは、その席から見える情報だけです。相手の手札は枚数と、公開情報からの推定が入ります。この推定では、盗賊で動いたカードの種類は、奪った人と奪われた人にもわからないものとして扱います。

### 発展カード

対局の画面の標準と同じ決まりです。サイコロを振る前は使えず、騎士は1ターンに1枚まで、ほかは何枚でも使えます。
`early_dev=True`（`--early-dev`）で振る前にも使え、`free_knights=True`（`--free-knights`）で騎士も何枚でも使えます。

### 交渉

1. 手番の人が、サイコロのあとに全員へ提案する（1ターンに `max_offers` 回、最初は2回まで）
2. ほかの人が、席の順に「受ける・断る・逆提案」で返事をする
3. 手番の人が、受けた人か逆提案した人から1人を選ぶか、取りやめる

学習しやすいように、対局の画面より簡単にしてあります。

- 出すカードともらうカードは、それぞれ1〜2枚（230通り）
- 手番でない人は、自分からは提案できない（逆提案はできる）
- 逆提案への逆提案はできない
- 成立しなかった提案は、同じターンにもう一度出せない

## 記録

`RunLogger` と `selfplay.py` は、`rl_logs/<日時>` に次のファイルを書きます。

| 名前 | 中身 |
|---|---|
| `games.csv` | 1局1行。勝った席、ターン数、盤コード、全員の得点、提案・逆提案・成立の回数、建てた数や使った騎士など。Excel で開ける |
| `summary.json` | AIごとの勝率（95%信頼区間つき）と平均点、打ち方の平均。最後に書く |
| `actions.jsonl` | 1局1行。seed と全部の手。`replay_steps` で対局を再現し、観測を作り直せる |
| `replays` | 再生アプリの形式の記録。`replay_every`（`--replay-every`）を付けたときだけ |

席の番号は 0 から始まります。

ルールや行動の番号を変えると、前の `actions.jsonl` は再現できなくなります。

## 自分のAIを対戦させる

`agents.py` に「環境を受け取って行動の番号を返すもの」を足し、`AGENTS` に名前を書くと、`selfplay.py` の `--agents` で使えます。
