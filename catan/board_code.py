"""盤の配置（タイル・数字・港）と、短い文字の「盤コード」の変換

枚数が決まっている駒の並べ方に、0から順に番号を付けて文字にする。乱数は使わないので、
プログラムが新しくなっても、同じコードはいつも同じ盤になる（ここの並び順や文字は変えないこと。変えるときは VERSION を増やす）。

コードは24文字: 形式の版(1) + 配置の番号(20) + 打ち間違いを見つける文字(3)
"""

import unicodedata

from catan_table import FRAME, custom_map

LETTERS = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # まぎらわしい I L O と、U は使わない
VERSION = "1"
BODY, CHECK = 20, 3
PRIME = 32749  # 32**3 より小さい素数。1文字の打ち間違いと、隣どうしの入れ違いは必ず見つかる

TILES = (("wood", 4), ("brick", 3), ("sheep", 4), ("wheat", 4), ("ore", 3), ("desert", 1))
NUMBERS = ((2, 1), (3, 2), (4, 2), (5, 2), (6, 2), (8, 2), (9, 2), (10, 2), (11, 2), (12, 1))
PORTS = (("wood", 1), ("brick", 1), ("sheep", 1), ("wheat", 1), ("ore", 1), ("any", 4))
PORT_EDGES = sorted(FRAME.ports)


def ways(stock):
    """枚数の決まった駒の並べ方の数"""
    n, total = 0, 1
    for _, k in stock:
        for i in range(1, k + 1):
            n += 1
            total = total * n // i
    return total


def rank(items, stock):
    """並びに付けた番号（0 から ways(stock)-1）"""
    left, total, n, out = dict(stock), ways(stock), len(items), 0
    for x in items:
        for kind, _ in stock:
            part = total * left[kind] // n  # 次に kind を置いたときの、残りの並べ方の数
            if kind == x:
                total, n = part, n - 1
                left[kind] -= 1
                break
            out += part
    return out


def unrank(value, stock):
    left, total, out = dict(stock), ways(stock), []
    for n in range(sum(left.values()), 0, -1):
        for kind, _ in stock:
            part = total * left[kind] // n
            if value < part:
                out.append(kind)
                total = part
                left[kind] -= 1
                break
            value -= part
    return out


def digits(value, n):
    out = ""
    for _ in range(n):
        value, d = divmod(value, 32)
        out = LETTERS[d] + out
    return out


def number(text):
    value = 0
    for c in text:
        value = value * 32 + LETTERS.index(c)
    return value


def encode(tiles, ports):
    """tiles は [資源, 数字] が19個、ports は {辺の番号: 種類}（custom_map と同じ形）"""
    custom_map(tiles, ports)  # 正しい配置かを確かめる
    ports = {int(e): kind for e, kind in ports.items()}
    value = rank([r for r, _ in tiles], TILES)
    value = value * ways(NUMBERS) + rank([n for r, n in tiles if r != "desert"], NUMBERS)
    value = value * ways(PORTS) + rank([ports[e] for e in PORT_EDGES], PORTS)
    body = VERSION + digits(value, BODY)
    code = body + digits(number(body) % PRIME, CHECK)
    return "-".join(code[i : i + 4] for i in range(0, len(code), 4))


def decode(code):
    """盤コードから (tiles, ports)。小文字・空白・区切りの有無は気にしない"""
    if not isinstance(code, str) or len(code) > 200:
        raise ValueError("盤コードが正しくありません")
    text = unicodedata.normalize("NFKC", code).upper().translate(str.maketrans("OIL", "011"))
    text = "".join(c for c in text if c not in "-_‐‑–—−ー" and not c.isspace())
    if len(text) != 1 + BODY + CHECK:
        raise ValueError(f"盤コードは{1 + BODY + CHECK}文字です（いまは{len(text)}文字）")
    if any(c not in LETTERS for c in text):
        raise ValueError("盤コードに使えない文字が入っています")
    body, check = text[:-CHECK], text[-CHECK:]
    if number(body) % PRIME != number(check):
        raise ValueError("盤コードが違います。打ち間違いがないか確かめてください")
    if body[0] != VERSION:
        raise ValueError("この盤コードは、新しい版のプログラムで作られています")
    value = number(body[1:])
    if value >= ways(TILES) * ways(NUMBERS) * ways(PORTS):
        raise ValueError("盤コードが正しくありません")
    value, p = divmod(value, ways(PORTS))
    t, n = divmod(value, ways(NUMBERS))
    numbers = iter(unrank(n, NUMBERS))
    tiles = [[r, None if r == "desert" else next(numbers)] for r in unrank(t, TILES)]
    return tiles, {str(e): kind for e, kind in zip(PORT_EDGES, unrank(p, PORTS))}


def read_board(body):
    """画面から届いた盤コード {"code"} か配置 {"board"} を確かめ、両方の形で返す"""
    board = body.get("board")
    if board is None:
        tiles, ports = decode(body.get("code"))
    elif isinstance(board, dict):
        tiles, ports = board.get("tiles"), board.get("ports")
    else:
        raise ValueError("盤の配置が正しくありません")
    return {"code": encode(tiles, ports), "tiles": tiles, "ports": ports}
