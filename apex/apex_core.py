"""APEX core: cards, combos, vectorised hand evaluation and range equity.

Card encoding: card = (rank << 2) | suit, rank 0..12 (2..A), suit 0..3 (c,d,h,s).
All heavy lifting is NumPy-vectorised so a full multiway equity estimate with
thousands of samples takes a few milliseconds on a laptop.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
RANKS = "23456789TJQKA"
SUITS = "cdhs"

# ---------------------------------------------------------------- cards

def card_from_str(text: str) -> int:
    text = text.strip()
    r = text[:-1].upper()
    if r == "10":
        r = "T"
    return (RANKS.index(r) << 2) | SUITS.index(text[-1].lower())


def card_to_str(card: int) -> str:
    return RANKS[card >> 2] + SUITS[card & 3]


# ---------------------------------------------------------------- 5-card table
_TABLE = np.load(_HERE / "data" / "five_card_scores.npy")
_COMB = np.zeros((53, 6), dtype=np.int64)
for _n in range(52):
    _v = 1
    for _k in range(1, 6):
        _v = _v * (_n - _k + 1) // _k if _k <= _n else 0
        _COMB[_n, _k] = _v

def _is_straight(mask: int) -> bool:
    m = mask | ((mask >> 12) & 1) << 13  # not used; see below
    ext = (mask << 1) | ((mask >> 12) & 1)  # bit0 = ace-low
    for low in range(10):
        if (ext >> low) & 0b11111 == 0b11111:
            return True
    return False


_STRAIGHT = np.array([_is_straight(m) for m in range(1 << 13)], dtype=bool)


def _STRAIGHT_SCALAR(mask: int) -> bool:
    return bool(_STRAIGHT[mask])


_SUBSETS = {n: list(combinations(range(n), 5)) for n in (5, 6, 7)}


def evaluate(cards: np.ndarray) -> np.ndarray:
    """Best-5 score for each row of an (N, k) int array, k in {5, 6, 7}."""
    cards = np.sort(np.asarray(cards, dtype=np.int64), axis=1)
    k = cards.shape[1]
    g = [None] + [_COMB[cards, j] for j in range(1, 6)]
    best = None
    for sub in _SUBSETS[k]:
        idx = g[1][:, sub[0]] + g[2][:, sub[1]] + g[3][:, sub[2]] + g[4][:, sub[3]] + g[5][:, sub[4]]
        s = _TABLE[idx]
        best = s if best is None else np.maximum(best, s)
    return best


def category(score: int) -> int:
    return int(score) >> 20


# ---------------------------------------------------------------- combos
COMBOS = np.array(list(combinations(range(52), 2)), dtype=np.int64)  # (1326, 2)
N_COMBOS = len(COMBOS)
# CONFLICT[c] -> boolean mask of combos containing card c
CONFLICT = np.zeros((52, N_COMBOS), dtype=bool)
for _i, (_a, _b) in enumerate(COMBOS):
    CONFLICT[_a, _i] = True
    CONFLICT[_b, _i] = True
COMBO_INDEX = {(int(a), int(b)): i for i, (a, b) in enumerate(COMBOS)}


def combo_index(c1: int, c2: int) -> int:
    a, b = (c1, c2) if c1 < c2 else (c2, c1)
    return COMBO_INDEX[(a, b)]


def dead_mask(cards) -> np.ndarray:
    m = np.zeros(N_COMBOS, dtype=bool)
    for c in cards:
        m |= CONFLICT[c]
    return m


def hand_class(c1: int, c2: int) -> str:
    r1, r2 = c1 >> 2, c2 >> 2
    if r1 < r2:
        r1, r2 = r2, r1
    if r1 == r2:
        return RANKS[r1] * 2
    return RANKS[r1] + RANKS[r2] + ("s" if (c1 & 3) == (c2 & 3) else "o")


COMBO_CLASS = [hand_class(int(a), int(b)) for a, b in COMBOS]


# ---------------------------------------------------------------- preflop ranking
def _load_rank() -> np.ndarray:
    """Per-combo preflop strength percentile in [0, 1], 1 = best (AA)."""
    path = _HERE / "data" / "preflop_rank.json"
    data = json.loads(path.read_text())
    order = data["order"]  # best -> worst class names
    # Percentile by combo-weighted cumulative position.
    weight = {c: (6 if len(c) == 2 else 4 if c.endswith("s") else 12) for c in order}
    total = sum(weight.values())
    pct = {}
    cum = 0
    for c in order:
        pct[c] = 1.0 - (cum + weight[c] / 2) / total
        cum += weight[c]
    return np.array([pct[c] for c in COMBO_CLASS])


PREFLOP_PCT = _load_rank() if (_HERE / "data" / "preflop_rank.json").exists() else None


def top_range(frac: float, floor: float = 0.0, soft: float = 0.03) -> np.ndarray:
    """Weights for the top `frac` of hands, softened at the edge."""
    frac = min(1.0, max(0.005, frac))
    cut = 1.0 - frac
    x = (PREFLOP_PCT - cut) / soft
    w = 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
    return floor + (1.0 - floor) * w


def band_range(lo_frac: float, hi_frac: float, top_weight: float = 0.3, soft: float = 0.03) -> np.ndarray:
    """Hands between top lo_frac and top hi_frac (e.g. a flatting range)."""
    hi = top_range(hi_frac, soft=soft)
    lo = top_range(lo_frac, soft=soft)
    return np.clip(hi - lo * (1.0 - top_weight), 0.0, 1.0)


# ---------------------------------------------------------------- board strength
def combo_strength(board: list[int]) -> np.ndarray:
    """Strength score in [0,1] for every combo on this board (made hand
    percentile, with draws credited). Dead combos get 0."""
    nb = len(board)
    dead = dead_mask(board)
    cards = np.concatenate([COMBOS, np.tile(np.array(board, dtype=np.int64), (N_COMBOS, 1))], axis=1)
    if dead.any():
        # combos sharing a board card would repeat a card (invalid evaluator index); give them a
        # live combo's cards — their score is discarded below anyway
        cards[dead, :2] = COMBOS[int(np.argmax(~dead))]
    scores = evaluate(cards).astype(np.float64)
    live = ~dead
    s_live = scores[live]
    order = np.argsort(np.argsort(s_live, kind="stable"), kind="stable")
    pct = np.zeros(N_COMBOS)
    # ties -> average rank via searchsorted
    sorted_s = np.sort(s_live)
    lo = np.searchsorted(sorted_s, s_live, side="left")
    hi = np.searchsorted(sorted_s, s_live, side="right")
    pct[live] = ((lo + hi) / 2.0) / max(1, len(s_live))
    del order
    if nb < 5:
        # draws
        suits_board = np.bincount(np.array(board) & 3, minlength=4)
        c1 = COMBOS[:, 0]
        c2 = COMBOS[:, 1]
        s1, s2 = c1 & 3, c2 & 3
        fd = np.zeros(N_COMBOS, dtype=bool)
        for s in range(4):
            cnt = suits_board[s] + (s1 == s) + (s2 == s)
            fd |= (cnt == 4) & ((s1 == s) | (s2 == s))
        # straight draws: number of ranks that would complete a straight using a hole card
        bmask = 0
        for c in board:
            bmask |= 1 << (c >> 2)
        r1, r2 = c1 >> 2, c2 >> 2
        full = (bmask | (1 << r1) | (1 << r2)).astype(np.int64)
        made = _STRAIGHT[full]
        outs = np.zeros(N_COMBOS, dtype=np.int64)
        for x in range(13):
            fx = full | (1 << x)
            outs += (_STRAIGHT[fx] & ~made & (not _STRAIGHT_SCALAR(bmask | (1 << x)))).astype(np.int64)
        oesd = outs >= 2
        gut = outs == 1
        draw = np.zeros(N_COMBOS)
        if nb == 3:
            draw = np.where(fd, 0.62, draw)
            draw = np.maximum(draw, np.where(oesd, 0.55, np.where(gut, 0.40, 0.0)))
            draw = np.where(fd & (oesd | gut), 0.75, draw)
        else:
            draw = np.where(fd, 0.55, draw)
            draw = np.maximum(draw, np.where(oesd, 0.48, np.where(gut, 0.33, 0.0)))
        pct = np.maximum(pct, draw)
    pct[dead] = 0.0
    return pct


# ---------------------------------------------------------------- equity
_RNG = np.random.default_rng()


def equity(hero: list[int], board: list[int], ranges: list[np.ndarray], n: int = 2000,
           rng: np.random.Generator | None = None) -> float:
    """Hero's pot share vs opponents drawn jointly from weighted ranges."""
    hero_s, opp_scores = showdown_scores(hero, board, ranges, n, rng)
    if not opp_scores:
        return 1.0
    best_opp = np.maximum.reduce(opp_scores)
    ties = np.sum(np.array(opp_scores) == hero_s, axis=0)
    share = np.where(hero_s > best_opp, 1.0,
                     np.where(hero_s == best_opp, 1.0 / (1.0 + ties), 0.0))
    return float(share.mean())


def showdown_scores(hero, board, ranges, n, rng=None, *, strict=False):
    """Return aligned ranks for hero and opponents on the same simulated boards."""
    rng = rng or _RNG
    known = list(hero) + list(board)
    dead = dead_mask(known)
    opp_cards = []
    valid = np.ones(n, dtype=bool)
    used_mask = np.zeros((n, 52), dtype=bool)
    used_mask[:, known] = True
    for w in ranges:
        w = np.where(dead, 0.0, np.maximum(w, 0.0))
        tot = w.sum()
        if tot <= 0:
            w = np.where(dead, 0.0, 1.0)
            tot = w.sum()
        idx = rng.choice(N_COMBOS, size=n, p=w / tot)
        cc = COMBOS[idx]
        rows = np.arange(n)
        clash = used_mask[rows, cc[:, 0]] | used_mask[rows, cc[:, 1]]
        valid &= ~clash
        used_mask[rows, cc[:, 0]] = True
        used_mask[rows, cc[:, 1]] = True
        opp_cards.append(cc)
    need = 5 - len(board)
    if valid.sum() < 50:
        if strict:
            return None
        valid[:] = True
    rows_n = int(valid.sum())
    used = used_mask[valid]
    if need > 0:
        keys = rng.random((rows_n, 52))
        keys[used] = 2.0
        run = np.argpartition(keys, need, axis=1)[:, :need]
        boards = np.concatenate([np.tile(np.array(board, dtype=np.int64), (rows_n, 1)), run], axis=1) if board else run
    else:
        boards = np.tile(np.array(board, dtype=np.int64), (rows_n, 1))
    hero_s = evaluate(np.concatenate([np.tile(np.array(hero, dtype=np.int64), (rows_n, 1)), boards], axis=1))
    opponent_scores = [
        evaluate(np.concatenate([cards[valid], boards], axis=1)) for cards in opp_cards
    ]
    return hero_s, opponent_scores
