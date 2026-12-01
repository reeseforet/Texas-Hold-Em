"""APEX: exploitative EV-maximising NLHE bot for the Bayou class tournament.

Format target: 6-max, 50 BB stacks reset every hand, score = cumulative profit.

Decision pipeline (every decision, ~10-60 ms):
  1. Opponent model: per-player VPIP / PFR / 3bet / postflop aggression /
     fold-to-bet, Bayesian-smoothed toward population priors.
  2. Range reconstruction: each live opponent's preflop range from their
     preflop action and stats, then narrowed street by street using the
     strength of every combo on that street's board and the action taken.
  3. Monte Carlo equity vs the joint opponent ranges (NumPy, thousands of samples).
  4. EV comparison of fold / check / call / several bet-raise sizes using
     modelled fold probabilities and equity vs the (tighter) calling range.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apex_core as core  # noqa: E402
from payouts import ShowdownPayouts  # noqa: E402

try:  # arena base class when running inside the research arena
    from arena.agents.base import Agent  # type: ignore
except Exception:  # pragma: no cover - standalone
    class Agent:  # type: ignore
        name = "apex"

        def __init__(self, seed: int = 0, **_):
            self.seed = seed

        def on_match_start(self, meta):
            pass

        def on_hand_start(self, obs):
            pass

        def on_hand_end(self, summary):
            pass

        def on_match_end(self, summary):
            pass


STREETS = ("preflop", "flop", "turn", "river")
AGGR = ("bet", "raise")
SIZE_SPLIT = 0.55  # bet/pot boundary between the fold_small and fold_big stats


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


# ======================================================================
# Opponent model
# ======================================================================
class PlayerStats:
    DEFAULT_PRIORS: dict = {}
    # (prior mean, prior strength) — priors describe a typical student bot field
    PRIORS = {
        "vpip": (0.35, 8.0),
        "pfr": (0.16, 8.0),
        "threebet": (0.07, 6.0),
        "aggr": (0.35, 8.0),      # postflop bet/raise share of postflop actions
        "fold_bet": (0.35, 8.0),  # folds when facing a postflop bet
        "fold_pre": (0.55, 6.0),  # folds when facing a single open (cold)
        "fold_3b": (0.46, 6.0),   # opener folds when facing a 3bet
        "fold_4b": (0.30, 4.0),   # 3bettor folds when facing a 4bet
        "bluff": (0.25, 4.0),     # turn/river aggression shown down with a weak hand
        "call_weak": (0.30, 4.0), # calls a river bet and shows a weak hand
        "fold_small": (0.36, 6.0), # folds facing a postflop bet <= ~half pot
        "fold_big": (0.46, 6.0),   # folds facing a postflop bet > ~half pot
        "fold_raise": (0.26, 6.0),
        "iso": (0.20, 6.0),
        "jam_3b": (0.30, 4.0),     # re-raises (vs calls) when facing a 3bet after opening        # raises when facing limper(s) and no raise preflop # folds facing a raise after betting/raising on that street
    }

    def __init__(self):
        self.PRIORS = dict(self.PRIORS)
        self.n = {k: 0.0 for k in self.PRIORS}
        self.x = {k: 0.0 for k in self.PRIORS}

    def add(self, key: str, hit: bool) -> None:
        self.n[key] += 1.0
        self.x[key] += 1.0 if hit else 0.0

    def get(self, key: str) -> float:
        m, k = self.PRIORS[key]
        return (self.x[key] + m * k) / (self.n[key] + k)

    def samples(self, key: str) -> float:
        return self.n[key]


class Model:
    def __init__(self):
        self.players: dict = {}

    def to_json(self) -> dict:
        return {str(k): {"n": v.n, "x": v.x} for k, v in self.players.items()}

    def load_json(self, data: dict, decay: float = 0.7) -> None:
        for pid, d in data.items():
            st = self.p(pid)
            for key in st.PRIORS:
                st.n[key] = d.get("n", {}).get(key, 0.0) * decay
                st.x[key] = d.get("x", {}).get(key, 0.0) * decay

    def p(self, pid) -> PlayerStats:
        st = self.players.get(pid)
        if st is None:
            st = self.players[pid] = PlayerStats()
        return st

    def learn_hand(self, history: list[dict], seat_ids: dict, me) -> None:
        """Update stats from a complete public hand history."""
        vpip = {}
        pfr = {}
        street = "preflop"
        current = 0
        raises_pre = 0
        limps_pre = 0
        raisers = []
        facing_bet = {}
        pot_prev = 0
        contrib = {}
        last_frac = 0.5
        aggr_st = set()
        for ev in history:
            t = ev.get("type")
            if t == "post":
                current = max(current, ev.get("amount", 0)) if street == "preflop" else current
                contrib[ev.get("seat")] = contrib.get(ev.get("seat"), 0) + ev.get("amount", 0)
                continue
            if t == "street" or (t == "action" and ev.get("street") != street):
                new = ev.get("street", street)
                if new != street:
                    street = new
                    current = 0
                    facing_bet = {}
                    aggr_st = set()
                    pot_prev += sum(contrib.values())
                    contrib = {}
                if t == "street":
                    continue
            if t != "action":
                continue
            seat = ev.get("seat")
            pid = seat_ids.get(seat, seat)
            act = ev.get("action")
            if street == "preflop":
                if pid != me:
                    st = self.p(pid)
                    if pid not in vpip:
                        vpip[pid] = False
                        pfr[pid] = False
                    if raises_pre == 0 and limps_pre > 0 and act in ("fold", "call", "raise", "check"):
                        st.add("iso", act in AGGR)
                    if act in ("fold", "call", "raise"):
                        my_raises = raisers.count(pid)
                        if raises_pre == 1 and my_raises == 0:
                            st.add("fold_pre", act == "fold")
                            st.add("threebet", act in AGGR)
                        elif raises_pre >= 2 and my_raises >= 1:
                            st.add("fold_3b" if my_raises == 1 and raises_pre == 2 else "fold_4b", act == "fold")
                            if my_raises == 1 and raises_pre == 2 and act != "fold":
                                st.add("jam_3b", act in AGGR)
                    if act in ("call", "raise", "bet"):
                        vpip[pid] = True
                    if act in AGGR:
                        pfr[pid] = True
                if act == "call" and raises_pre == 0:
                    limps_pre += 1
                if act in AGGR:
                    raises_pre += 1
                    raisers.append(pid)
                    current = ev.get("amount", current)
            else:
                if pid != me:
                    st = self.p(pid)
                    if act in ("bet", "raise", "call", "check"):
                        st.add("aggr", act in AGGR)
                    if current > 0 and act in ("fold", "call", "raise") and contrib.get(seat, 0) > 0 and seat in aggr_st:
                        st.add("fold_raise", act == "fold")
                    if current > 0 and act in ("fold", "call", "raise"):
                        st.add("fold_bet", act == "fold")
                        st.add("fold_small" if last_frac <= SIZE_SPLIT else "fold_big", act == "fold")
                if act in AGGR:
                    aggr_st.add(seat)
                    amt = ev.get("amount", current)
                    pot_now = pot_prev + sum(contrib.values())
                    last_frac = (amt - current) / max(1, pot_now)
                    current = amt
            # track street contributions so bet sizes can be measured relative to the pot
            if act == "call":
                contrib[seat] = current
            elif act in AGGR:
                contrib[seat] = ev.get("amount", current)
        for pid, v in vpip.items():
            st = self.p(pid)
            st.add("vpip", v)
            st.add("pfr", pfr[pid])

    def learn_showdown(self, history, shown, board, seat_ids, me) -> None:
        """shown: {seat: [c1, c2]} (ints). Learn bluffing / station tendencies."""
        if len(board) != 5 or not shown:
            return
        strength = core.combo_strength(board)
        for seat, cards in shown.items():
            pid = seat_ids.get(seat, seat)
            if pid == me or len(cards) != 2:
                continue
            s = float(strength[core.combo_index(cards[0], cards[1])])
            st = self.p(pid)
            for ev in history:
                if ev.get("type") != "action" or ev.get("seat") != seat:
                    continue
                street, act = ev.get("street"), ev.get("action")
                if street in ("turn", "river") and act in AGGR:
                    st.add("bluff", s < 0.45)
                if street == "river" and act == "call":
                    st.add("call_weak", s < 0.40)


# ======================================================================
# Bot
# ======================================================================
class Bot(Agent):
    name = "apex"
    version = "1.0"
    # overrides for a table of strong bots (client --final); chosen from placement tests (dev_log E57)
    FINAL_MODE = {"openlimp": 0.0, "limp_pct": 0.45}

    def __init__(self, seed: int = 0, samples: int | None = None, *, side_pots=False, **kwargs):
        try:
            super().__init__(seed=seed, **kwargs)
        except TypeError:
            super().__init__()
        self.rng = np.random.default_rng(seed or None)
        self.samples = int(samples or os.environ.get("APEX_SAMPLES", 2000))
        self.side_pots = side_pots
        self.payout_decisions = 0
        self.payout_fallbacks = 0
        self.model = Model()
        self._strength_cache: dict = {}
        self.params = dict(
            open_tight=1.2,     # multiplier on open ranges
            realize_ip=1.2,
            realize_oop=0.97,
            raise_fold_mult=0.75,  # opp fold rate vs raises relative to vs bets
            value_bias=0.0,
            iso_mult=1.0,
            post_real_shift=0.0,  # added to postflop realisation (non-river)
            fold_base=0.65,     # fold_prob = fold_bet * (fold_base + fold_slope*size)
            fold_slope=0.45,
            xr_penalty=0.04,    # bet penalty when called equity < .5 (non-river)
            call_mult=0.85,     # callers' contribution factor in bet EV
            three_ip=3.0,
            three_oop=3.6,
            jam_frac=0.4,       # preflop raise above this share of stack -> jam
            raise_mult=2.8,     # postflop raise size multiplier
            raise_jam=0.6,
            bet_jam=0.8,
            bb_raise_pct=0.12,
            limp_pct=0.45,
            yet_fold=0.92,      # fold-equity factor per player yet to act preflop
            multi_pen=0.0,      # postflop realisation cut per extra opponent
            low_eq_pen=0.0,     # realisation cut for hands with eq < .3 (max at eq 0)
            overbet=0.2,        # consider 1.5x/2x pot bets when every opp fold_bet < this
            small_raise=0.0,    # 1 -> also consider a 2.2x postflop raise
            station_size=1.5,   # extra open size (bb) per sticky player behind
            callers_mode=1.0,   # 1 -> expected #callers from per-opp fold rates (not capped at 2)
            steal_adj=3.0,      # widen/narrow opens by how often players behind fold to opens
            bluff_read=0.0,     # >0: honest bettors (low showdown bluff rate) get tighter betting ranges
            size_model=2.0,     # 1 -> per-opp fold rate vs bet size from fold_small/fold_big
            size_min_n=0.0,     # samples needed in both size buckets before size_model applies
            river_fold=1.0,     # multiplier on opponents' fold rate on the river
            turn_fold=1.0,      # multiplier on opponents' fold rate on the turn
            fine_sizes=0.0,     # 1 -> postflop bets also consider 1/4, 1/2, 4/5 pot
            size_gate=1.2,      # z-score of (fold_big - fold_small) needed for size_model=2
            post_cheap=0.0,     # postflop (non-river) calls of <= this pot fraction get post_cheap_bonus realisation
            post_cheap_bonus=0.1,
            cheap_call=0.0,     # facing a raise costing <= this many bb: add cheap_bonus to realisation
            cheap_bonus=0.3,
            limp_min=0.0,       # open-limp only hands with preflop percentile >= this (fold true trash)
            iso_pfr_max=1.0,    # iso_guard only counts players with pfr below this (selective iso-raisers, not maniacs)
            soft_gate=0.0,      # >0: limping / cheap-call bonus only with a soft player involved (vpip-pfr >= this)
            soft_fb=0.0,        # ... or a player whose fold_bet <= this
            jam_aware=0.0,      # 1 -> 3bet EV accounts for the raiser jamming (learned jam_3b)
            cheap_pfr=0.0,      # >0: cheap_bonus scales from 0 (raiser pfr .08) to full (pfr >= this)
            rejam_model=0.0,    # 1 -> re-raise after own raise was re-raised uses first range x (1 - fold_3b)
            size_read=0.6,      # >0: postflop range narrowing tightens for big bets, loosens for small ones
            open_size=2.5,      # base open size in bb
            iso_guard=0.0,      # >0 (with limp_guard>0): no limping when a player behind iso-raises limps above this rate
            limp_guard=0.0,     # >0: no limping when a player yet to act has pfr above this
            openlimp=0.0,       # >0: open-limp (not fold) non-opening hands when <= this many players behind
            overlimp=1.0,       # >0: call behind limpers with the top share of hands not opened
            raise_model=0.0,    # 1 -> fold rate vs our raises from learned fold_raise (not fold_bet x mult)
            three_station=0.0,  # extra 3bet size (x open) per unit fold_3b below 0.4
            gated_mid=0.78,     # >0: extra bet size (pot frac) when some opp shows a size-step fold pattern
            size_shrink=3.0,    # prior weight pulling fold_small/fold_big toward fold_bet
            size_split=0.8,     # bet/pot split between fold_small and fold_big stats
            prior_k=1.0,        # multiplier on all prior strengths (lower = adapt faster)
            trap=0.0,           # >0: check EV credits bets induced from aggressive players behind
            pre_multi=0.0,      # >0: preflop re-raises also evaluate a jam (value = EV margin in bb)
            pf_bb=0.0,          # >0: unopened pot with effective stack <= this many bb -> shove or fold
            jam_call_k=0.6,     # share of a player's (1 - fold_pre) that calls a short-stack shove
            pf_margin=0.0,      # shove only when EV beats folding by this many bb
            jam_eq_min=0.0,     # >0: no preflop re-raise jam with equity (vs current ranges) below this ...
            jam_deep=25.0,      # ... when the effective stack is deeper than this many bb
            fe_cap=3.0,         # cap on the raise-size multiple used in preflop re-raise fold equity (jams = ~7x)
            bust_pen=0.0,       # >0: extra cost on the losing side of all-ins that can bust us (placement)
            eff_cap=1.0,        # 1 -> preflop sizing/jam EV capped at the deepest live opponent (carry stacks)
        )
        self.params.update({k: v for k, v in kwargs.items() if k in self.params})
        if os.environ.get("APEX_PARAMS"):
            import json
            self.params.update(json.loads(os.environ["APEX_PARAMS"]))
        global SIZE_SPLIT
        SIZE_SPLIT = float(self.params["size_split"])
        if "samples" in self.params:
            self.samples = int(self.params.pop("samples"))
        # prior overrides: prior_<stat>=mean
        if not PlayerStats.DEFAULT_PRIORS:
            PlayerStats.DEFAULT_PRIORS = dict(PlayerStats.PRIORS)
        PlayerStats.PRIORS = dict(PlayerStats.DEFAULT_PRIORS)
        for k, v in list(self.params.items()):
            if k.startswith("prior_") and k[6:] in PlayerStats.PRIORS:
                PlayerStats.PRIORS[k[6:]] = (float(v), PlayerStats.PRIORS[k[6:]][1])
        if self.params.get("prior_k", 1.0) != 1.0:
            PlayerStats.PRIORS = {k: (m, w * self.params["prior_k"]) for k, (m, w) in PlayerStats.PRIORS.items()}

    # ------------------------------------------------------------------ hooks
    def on_match_start(self, meta):
        self.model = Model()

    def on_hand_end(self, summary):
        if os.environ.get("APEX_TRACE") and self._my_seat is not None:
            import json
            with open(os.environ["APEX_TRACE"], "a") as fh:
                fh.write(json.dumps({"end": True, "net": summary.get("net", {}).get(str(self._my_seat), 0),
                                     "showdown": summary.get("showdown")}) + "\n")
        try:
            hist = summary.get("public_history") or []
            seat_ids = summary.get("_seat_ids") or {}
            me = seat_ids.get(self._my_seat, self._pid.get(self._my_seat, self._my_seat))
            self.model.learn_hand(hist, seat_ids, me)
            shown = {}
            for h in summary.get("showdown_hands") or []:
                cards = [core.card_from_str(c) for c in h.get("cards", [])]
                if len(cards) == 2:
                    shown[h["seat"]] = cards
            board = [core.card_from_str(c) for c in summary.get("board") or []]
            self.model.learn_showdown(hist, shown, board, seat_ids, me)
        except Exception:
            if os.environ.get("APEX_DEBUG"):
                import traceback
                traceback.print_exc()
        self._strength_cache.clear()

    _my_seat = None
    _pid: dict = {}

    def _mp(self, seat):
        return self.model.p(self._pid.get(seat, seat))

    # ------------------------------------------------------------------ helpers
    def _strength(self, board: list[int]) -> np.ndarray:
        key = tuple(board)
        s = self._strength_cache.get(key)
        if s is None:
            s = core.combo_strength(board)
            self._strength_cache[key] = s
        return s

    @staticmethod
    def _act_order(obs) -> list[int]:
        """Seats in postflop acting order (first to act first)."""
        seats = sorted(p["seat"] for p in obs["players"])
        btn = obs.get("button")
        n = len(seats)
        if btn in seats:
            i = seats.index(btn)
            order = seats[i + 1:] + seats[: i + 1]
        else:
            order = seats
        if n == 2:  # heads-up: button acts last postflop too
            pass
        return order

    # ------------------------------------------------------------------ range building
    def _opp_ranges(self, obs, hist, live_opps):
        """Reconstruct a weight vector over 1326 combos for each live opponent."""
        bb = obs["big_blind"]
        ranges = {}
        n_players = obs.get("num_players", 6)
        order_pre = self._preflop_order(obs)
        pre = [e for e in hist if e.get("type") == "action" and e.get("street") == "preflop"]
        # preflop context per opponent
        for seat in live_opps:
            st = self._mp(seat)
            vpip, pfr, tb = st.get("vpip"), st.get("pfr"), st.get("threebet")
            w = None
            raises_before = 0
            my_acts = []
            for e in pre:
                if e["seat"] == seat:
                    my_acts.append((e["action"], raises_before, e.get("amount", 0)))
                if e["action"] in AGGR:
                    raises_before += 1
            # position factor: later position opens wider
            pos_i = order_pre.index(seat) if seat in order_pre else 0
            behind = max(0, len(order_pre) - 1 - pos_i)
            pos_f = {0: 1.3, 1: 1.6, 2: 1.4, 3: 1.1, 4: 0.9}.get(behind, 0.75)
            if n_players == 2:
                pos_f = 2.2
            if not my_acts:
                w = np.ones(core.N_COMBOS)  # blinds that have not acted yet / walks
            else:
                last_aggr = [a for a in my_acts if a[0] in AGGR]
                if last_aggr:
                    nr = max(a[1] for a in last_aggr)
                    amt = last_aggr[-1][2]
                    if nr == 0:
                        frac = min(0.9, pfr * pos_f)
                    elif nr == 1:
                        frac = min(0.6, max(0.02, tb * 1.1))
                    else:
                        frac = min(0.3, max(0.015, tb * 0.45))
                    if self.params["rejam_model"] and len(last_aggr) >= 2:
                        # re-raising after their own raise was re-raised: their continuing range is
                        # their first raising range minus what they fold to re-raises
                        n0 = last_aggr[0][1]
                        base = min(0.9, pfr * pos_f) if n0 == 0 else min(0.6, max(0.02, tb * 1.1))
                        cont = 1.0 - (st.get("fold_3b") if n0 == 0 else st.get("fold_4b"))
                        frac = max(frac, min(0.9, base * max(0.08, cont)))
                    # all-in sized raises are tighter for sane players
                    if self.params["eff_cap"]:
                        pl_ = next((p for p in obs["players"] if p["seat"] == seat), None)
                        is_jam = bool(pl_ and pl_.get("all_in")) and my_acts[-1][0] in AGGR and amt >= 25 * bb
                    else:
                        is_jam = amt >= obs.get("starting_stack_guess", 50 * bb) * 0.9
                    if is_jam and nr >= 1:
                        frac *= 0.8
                    w = core.top_range(frac, floor=0.0)
                else:
                    act, nr, _ = my_acts[-1]
                    if act == "check":  # BB check
                        w = 1.0 - 0.75 * core.top_range(min(0.5, pfr * 1.2))
                    elif act == "call":
                        if nr == 0:  # limp
                            w = core.band_range(min(0.3, pfr), min(1.0, vpip * 1.1), top_weight=0.35)
                        else:
                            lo = min(0.25, tb if nr == 1 else tb * 0.5)
                            hi = min(1.0, max(lo + 0.03, (vpip - pfr) * 1.0 + pfr) * (1.0 if nr == 1 else 0.45))
                            w = core.band_range(lo, hi, top_weight=0.3)
                    else:
                        w = np.ones(core.N_COMBOS)
            ranges[seat] = np.asarray(w, dtype=np.float64)

        # bet size (fraction of the pot before the bet) for each postflop aggressive action
        size_of = {}
        if self.params["size_read"]:
            pot_prev, contrib, cur_st, current = 0, {}, "preflop", 0
            for e in hist:
                stt = e.get("street", cur_st)
                if stt != cur_st:
                    pot_prev += sum(contrib.values())
                    contrib, cur_st, current = {}, stt, 0
                sx, a = e.get("seat"), e.get("action")
                if e.get("type") == "post":
                    contrib[sx] = contrib.get(sx, 0) + e.get("amount", 0)
                    current = max(current, contrib[sx])
                    continue
                if a == "call":
                    contrib[sx] = current
                elif a in AGGR:
                    amt = e.get("amount", current)
                    if cur_st != "preflop":
                        size_of[id(e)] = (amt - current) / max(1, pot_prev + sum(contrib.values()))
                    contrib[sx] = amt
                    current = amt

        # postflop narrowing street by street
        board_all = [core.card_from_str(c) for c in obs["board"]]
        nboard = {"flop": 3, "turn": 4, "river": 5}
        for street in ("flop", "turn", "river"):
            evs = [e for e in hist if e.get("type") == "action" and e.get("street") == street]
            if not evs or len(board_all) < nboard[street]:
                continue
            strength = self._strength(board_all[: nboard[street]])
            facing = False
            raise_count = 0
            for e in evs:
                seat, act = e["seat"], e["action"]
                if seat in ranges:
                    st = self._mp(seat)
                    ag = st.get("aggr")
                    fb = st.get("fold_bet")
                    if act in AGGR:
                        # aggressive players bet a wider (weaker) range
                        t = 0.78 - 0.45 * (ag - 0.2) + (0.08 if facing else 0.0) + 0.06 * raise_count
                        t = min(0.93, max(0.35, t))
                        floor = min(0.5, 0.06 + 0.5 * max(0.0, ag - 0.25) + 0.6 * max(0.0, st.get("bluff") - 0.25))
                        if facing:
                            floor *= 0.6
                        if self.params["bluff_read"]:
                            b_ = st.get("bluff")
                            if b_ < 0.25:
                                floor *= max(0.2, b_ / 0.25)
                                t = min(0.95, t + self.params["bluff_read"] * (0.25 - b_))
                        if self.params["size_read"] and id(e) in size_of:
                            # big bets/raises are stronger (and bluff less) than small ones
                            xs = size_of[id(e)] - 0.6
                            t = min(0.95, max(0.3, t + max(-0.1, min(0.15, self.params["size_read"] * xs))))
                            floor *= max(0.3, 1.0 - 2.0 * self.params["size_read"] * max(0.0, xs))
                        m = floor + (1 - floor) / (1 + np.exp(-(strength - t) / 0.06))
                        ranges[seat] = ranges[seat] * m
                    elif act == "call":
                        t = 0.15 + 0.6 * fb + 0.08 * raise_count - 0.4 * max(0.0, st.get("call_weak") - 0.3)
                        floor = max(0.05, 0.5 - fb)
                        m = floor + (1 - floor) / (1 + np.exp(-(strength - t) / 0.08))
                        ranges[seat] = ranges[seat] * m
                    elif act == "check":
                        # mostly cap the range (strong hands usually bet)
                        cap = 0.55 if ag > 0.25 else 0.25
                        m = 1.0 - cap / (1 + np.exp(-(strength - 0.85) / 0.05))
                        ranges[seat] = ranges[seat] * m
                if act in AGGR:
                    facing = True
                    raise_count += 1
        return ranges

    def _preflop_order(self, obs) -> list[int]:
        """Seats in preflop acting order (UTG first ... BB last)."""
        seats = sorted(p["seat"] for p in obs["players"])
        bbs = obs.get("big_blind_seat")
        if bbs in seats:
            i = seats.index(bbs)
            return seats[i + 1:] + seats[: i + 1]
        return seats

    # ------------------------------------------------------------------ action utils
    def _bet_action(self, obs, target: int):
        legal = obs["legal_actions"]
        opt = legal.get("bet") or legal.get("raise")
        if not opt:
            if legal.get("call"):
                return {"type": "call"}
            return {"type": "check"} if legal.get("check") else {"type": "fold"}
        target = int(max(opt["min"], min(opt["max"], round(target))))
        # if we'd leave a tiny stack behind, just shove
        if opt["max"] - target < 0.25 * target:
            target = opt["max"]
        kind = "bet" if legal.get("bet") else "raise"
        return {"type": kind, "amount": int(target)}

    def _passive(self, obs, call_ok: bool):
        legal = obs["legal_actions"]
        if legal.get("check"):
            return {"type": "check"}
        if call_ok and legal.get("call"):
            return {"type": "call"}
        return {"type": "fold"}

    # ------------------------------------------------------------------ main
    def get_action(self, obs):
        try:
            return self._decide(obs)
        except Exception as exc:  # never crash at the table
            self.fallbacks = getattr(self, "fallbacks", 0) + 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            if os.environ.get("APEX_DEBUG"):
                import traceback
                traceback.print_exc()
            legal = obs.get("legal_actions", {})
            return {"type": "check"} if legal.get("check") else {"type": "fold"}

    def _decide(self, obs):
        # per-decision seed from the visible state: identical spots get identical samples, so
        # paired tests only diverge where a change actually matters (big variance cut)
        try:
            import zlib
            key = repr((obs.get("hole_cards"), obs.get("board"), obs.get("seat"),
                        [(e.get("seat"), e.get("action"), e.get("amount")) for e in obs.get("action_history", [])]))
            self.rng = np.random.default_rng(zlib.crc32(key.encode()))
        except Exception:
            pass
        act = self._decide_inner(obs)
        if os.environ.get("APEX_TRACE"):
            import json
            with open(os.environ["APEX_TRACE"], "a") as fh:
                fh.write(json.dumps({"street": obs["street"], "hole": obs["hole_cards"], "board": obs["board"], "stack": obs["stack"], "sc": obs.get("street_contrib", 0),
                                     "pot": obs["pot"], "to_call": obs["to_call"], "pos": obs.get("position"),
                                     "hist": [(e.get("seat"), e.get("action"), e.get("amount")) for e in obs.get("action_history", []) if e.get("type") == "action"],
                                     "me": obs["seat"], "act": act, "dbg": getattr(self, "_dbg", None)}) + "\n")
            self._dbg = None
        return act

    def _decide_inner(self, obs):
        self._my_seat = obs["seat"]
        self._pid = {p["seat"]: p.get("pid", p["seat"]) for p in obs["players"]}
        hero = [core.card_from_str(c) for c in obs["hole_cards"]]
        board = [core.card_from_str(c) for c in obs["board"]]
        hist = [e for e in obs.get("action_history", []) if e.get("type") in ("action", "post")]
        me = obs["seat"]
        live_opps = [p["seat"] for p in obs["players"]
                     if not p["is_me"] and not p["folded"] and p.get("cards_in_hand", 2)]
        if not live_opps:
            return self._passive(obs, True)
        bb = obs["big_blind"]
        mystack = obs["stack"]
        obs.setdefault("starting_stack_guess", mystack + obs.get("total_contrib", 0))
        ranges = self._opp_ranges(obs, hist, live_opps)
        if obs["street"] == "preflop":
            return self._preflop(obs, hero, hist, live_opps, ranges)
        return self._postflop(obs, hero, board, hist, live_opps, ranges)

    # ------------------------------------------------------------------ preflop
    def _preflop(self, obs, hero, hist, live_opps, ranges):
        bb = obs["big_blind"]
        legal = obs["legal_actions"]
        me = obs["seat"]
        pct = float(core.PREFLOP_PCT[core.combo_index(*hero)])  # 1 = AA
        pre = [e for e in hist if e.get("type") == "action" and e.get("street") == "preflop"]
        raises = [e for e in pre if e["action"] in AGGR]
        limpers = [e for e in pre if e["action"] == "call" and not raises]
        order = self._preflop_order(obs)
        pos_i = order.index(me) if me in order else 0
        behind = len([s for s in order[pos_i + 1:] if s in live_opps or s not in [e["seat"] for e in pre]])
        behind = max(0, len(order) - 1 - pos_i)
        n_players = len(order)
        pot = obs["pot"]
        to_call = obs["to_call"]
        stack = obs["stack"]
        my_contrib = obs.get("street_contrib", 0)
        eff_total = stack + my_contrib  # chips I can commit this street in total
        if self.params["eff_cap"]:
            # carry stacks: never plan to commit more than the deepest live opponent can match
            deepest = max((p["stack"] + p.get("street_contrib", 0)) for p in obs["players"] if p["seat"] in live_opps)
            eff_total = min(eff_total, deepest)

        # average looseness of players yet to act / in pot
        loose = np.mean([self._mp(s).get("vpip") for s in live_opps]) if live_opps else 0.35

        if not raises:
            # ---------------- unopened (maybe limpers)
            open_frac = {0: 0.45, 1: 0.44, 2: 0.42, 3: 0.27, 4: 0.20, 5: 0.16}.get(behind, 0.15)
            if n_players == 2:
                open_frac = 0.78 if behind == 1 else 0.0
            if behind == 0:
                open_frac = 0.0  # BB: handled below as option
            # vs a loose table, cut speculative opens (less fold equity)
            if loose > 0.45:
                open_frac *= 0.85
            open_frac *= self.params["open_tight"]
            if self.params["steal_adj"] and behind > 0:
                acted0 = {e["seat"] for e in pre}
                fb_ = [self._mp(s_).get("fold_pre") for s_ in order[pos_i + 1:] if s_ not in acted0]
                if fb_:
                    open_frac *= max(1.0, 1.0 + self.params["steal_adj"] * (float(np.mean(fb_)) - 0.55))
            open_frac = min(1.0, open_frac)
            if limpers:
                open_frac *= 0.75
            size = self.params["open_size"] * bb + len(limpers) * bb
            if loose > 0.5:
                size += 0.5 * bb
            if limpers:
                # limpers who rarely fold to raises: isolate bigger with our (stronger) range
                lf = np.mean([self._mp(e["seat"]).get("fold_pre") for e in limpers])
                size += (1.0 + 2.0 * max(0.0, 0.5 - lf)) * bb * len(limpers) * self.params["iso_mult"]
            if behind == 1 and n_players > 2:  # SB vs BB
                size = 3.0 * bb
            if self.params["station_size"] and behind > 0:
                acted_pre = {e["seat"] for e in pre}
                sticky = sum(max(0.0, 0.55 - self._mp(s_).get("fold_pre"))
                             for s_ in order[pos_i + 1:] if s_ not in acted_pre)
                size += self.params["station_size"] * bb * sticky
            if self.params["pf_bb"] and behind > 0 and eff_total <= self.params["pf_bb"] * bb and legal.get("raise"):
                # short effective stack: shove or fold (no open-limp / small open to fold later)
                acted_p = {e["seat"] for e in pre}
                rest = [s_ for s_ in live_opps if s_ not in acted_p] + [e["seat"] for e in limpers]
                shares = [min(0.6, max(0.04, (1.0 - self._mp(s_).get("fold_pre")) * self.params["jam_call_k"]))
                          for s_ in rest]
                f_all = float(np.prod([1.0 - c for c in shares])) if shares else 1.0
                invest = eff_total - my_contrib
                ev_j = f_all * pot
                if f_all < 1.0:
                    # equity vs the most likely single caller's calling range (the widest caller)
                    ci = int(np.argmax(shares))
                    eq_c = core.equity(hero, [], [self._top_share(ranges[rest[ci]], shares[ci])],
                                       n=max(500, self.samples // 3), rng=self.rng)
                    final_pot = pot + invest + min(eff_total, self._mp_stack(obs, rest[ci])) - self._contrib(obs, rest[ci])
                    ev_j += (1.0 - f_all) * (eq_c * final_pot - invest)
                self._dbg = {"pf_ev": round(ev_j, 1), "f": round(f_all, 2)}
                if ev_j > self.params["pf_margin"] * bb:
                    return self._bet_action(obs, eff_total)
                return self._passive(obs, False)
            if behind == 0:
                # big blind option vs limpers: raise strong hands for value
                if pct > 1 - self.params["bb_raise_pct"] and limpers:
                    return self._bet_action(obs, 4 * bb + len(limpers) * bb)
                return self._passive(obs, False)
            if pct >= 1 - open_frac:
                return self._bet_action(obs, size)
            if self.params["limp_guard"]:
                acted_g = {e["seat"] for e in pre}
                pfr_behind = [self._mp(s_).get("pfr") for s_ in order[pos_i + 1:] if s_ not in acted_g]
                iso_behind = [self._mp(s_).get("iso") for s_ in order[pos_i + 1:]
                              if s_ not in acted_g and self._mp(s_).get("pfr") < self.params["iso_pfr_max"]]
                if self.params["iso_guard"] and iso_behind and max(iso_behind) > self.params["iso_guard"]:
                    return self._passive(obs, False)
                if self.params["limp_guard"] < 1.0 and pfr_behind and max(pfr_behind) > self.params["limp_guard"]:
                    return self._passive(obs, False)  # an aggressive player behind punishes limps
            acted_s = {e["seat"] for e in pre}
            soft_ok = self._soft_present([e["seat"] for e in limpers] +
                                         [s_ for s_ in order[pos_i + 1:] if s_ not in acted_s and s_ in live_opps])
            if limpers and soft_ok and self.params["overlimp"] and pct >= 1 - self.params["overlimp"] and to_call <= bb:
                return self._passive(obs, True)  # cheap multiway pot with a playable hand
            if not limpers and soft_ok and self.params["openlimp"] and 1 < behind <= self.params["openlimp"] and to_call <= bb and n_players > 2                     and pct >= self.params["limp_min"]:
                return self._passive(obs, True)  # open-limp late instead of folding
            # limp-complete from SB with decent hands when BB is passive
            if behind == 1 and to_call <= bb // 2 and pct >= (self.params["limp_pct"] if soft_ok else 0.45) and n_players > 2:
                return self._passive(obs, True)
            return self._passive(obs, False)

        # ---------------- facing raise(s)
        nr = len(raises)
        acted = {e["seat"] for e in pre}
        in_pot = [s for s in live_opps if s in acted]          # voluntarily involved
        yet = [s for s in live_opps if s not in acted]         # still to act (incl. blinds)
        opp_ranges = [ranges[s] for s in in_pot]
        eq = core.equity(hero, [], opp_ranges, n=max(600, self.samples // 2), rng=self.rng)
        raiser = raises[-1]["seat"]
        cur = obs["current_bet"]
        ip = self._is_ip_vs(obs, raiser)
        multi = len(in_pot)
        realize = (self.params["realize_ip"] if ip else self.params["realize_oop"]) - 0.05 * (multi - 1) - 0.025 * len(yet)
        if self.params["cheap_call"] and to_call <= self.params["cheap_call"] * bb and self._soft_present(live_opps):
            cb = self.params["cheap_bonus"]
            if self.params["cheap_pfr"]:
                # only loose raisers give the implied odds; tight raisers' small raises are strong
                rp = self._mp(raises[-1]["seat"]).get("pfr")
                cb *= min(1.0, max(0.0, (rp - 0.08) / max(1e-6, self.params["cheap_pfr"] - 0.08)))
            realize += cb  # cheap calls: big implied odds vs this field
        if to_call >= stack:  # facing all-in (or effectively)
            realize = 1.0
        price = to_call / (pot + to_call)
        spr_after = (stack - to_call) / max(1, pot + to_call)
        if spr_after < 1.0:
            realize = max(realize, 0.97)

        # value raise / shove threshold
        rf = self._mp(raiser)
        fold_vs = rf.get("fold_3b") if nr == 1 else rf.get("fold_4b") if nr == 2 else rf.get("fold_4b") * 0.5
        P_ = self.params
        three_size = cur * (self.params["three_ip"] if ip else self.params["three_oop"]) + (pot - cur - my_contrib) * 0.5
        if P_["three_station"] and nr == 1:
            three_size += P_["three_station"] * cur * max(0.0, 0.4 - fold_vs)
        if nr >= 2:
            three_size = cur * 2.3
        can_raise = bool(legal.get("raise"))
        if can_raise:
            t0 = min(eff_total, three_size)
            if t0 > self.params["jam_frac"] * eff_total:
                t0 = eff_total  # jam instead of awkward sizing
            targets = [t0]
            if self.params["pre_multi"] and t0 < eff_total:
                targets.append(eff_total)  # also evaluate a jam
            ev_raise, target = -1e9, t0
            if self.params["jam_eq_min"] and eff_total > self.params["jam_deep"] * bb and eq < self.params["jam_eq_min"]:
                # deep fold-equity jams with junk get called by competent bots: keep the raise only if not a jam
                targets = [t for t in targets if t < 0.9 * eff_total]
            for tg in targets:
                invest = tg - my_contrib
                # EV of raising: fold equity + equity when called (vs top of range)
                f = min(0.85, max(0.0, fold_vs * (0.8 + 0.3 * min(self.params["fe_cap"], tg / max(cur, 1)) / 3.0)))
                for s_ in in_pot:
                    if s_ != raiser:  # cold callers also need to fold
                        f *= min(0.9, self._mp(s_).get("fold_pre") * 1.2)
                for s_ in yet:
                    f *= self.params["yet_fold"]
                # tighten caller's range to the top (1-f) share of their range
                call_rng = [self._top_share(ranges[s], 1.0 - f) if s == raiser else self._top_share(ranges[s], 0.4) for s in in_pot]
                eq_c = core.equity(hero, [], call_rng, n=max(500, self.samples // 3), rng=self.rng)
                real_c = 1.0 if tg >= eff_total else (0.95 if ip else 0.88)
                final_pot = pot + invest + (tg - self._contrib(obs, raiser))
                ev_t = f * pot + (1 - f) * (eq_c * real_c * final_pot - invest)
                if self.params["jam_aware"] and tg < eff_total and nr == 1:
                    # the raiser may re-raise all-in with the top of their continuing range
                    q = rf.get("jam_3b")
                    jam_rng = [self._top_share(ranges[raiser], max(0.02, (1.0 - f) * q))]
                    eq_j = core.equity(hero, [], jam_rng, n=max(400, self.samples // 4), rng=self.rng)
                    jam_pot = pot + (eff_total - my_contrib) + (eff_total - self._contrib(obs, raiser))
                    ev_jam = max(-invest, eq_j * jam_pot - (eff_total - my_contrib))
                    ev_flat = eq_c * real_c * final_pot - invest
                    ev_t = f * pot + (1 - f) * ((1 - q) * ev_flat + q * ev_jam)
                if tg >= eff_total and tg != t0:
                    ev_t -= self.params["pre_multi"] * bb  # margin: only jam when clearly better
                if self.params["bust_pen"] and tg >= 0.9 * (stack + my_contrib) and self._covered(obs, live_opps):
                    ev_t -= self.params["bust_pen"] * (1 - f) * (1 - eq_c) * invest
                if ev_t > ev_raise:
                    ev_raise, target = ev_t, tg
        else:
            ev_raise = -1e9
        ev_call = eq * realize * (pot + to_call) - to_call if legal.get("call") else -1e9
        if self.params["bust_pen"] and legal.get("call") and to_call >= 0.9 * stack and self._covered(obs, live_opps):
            ev_call -= self.params["bust_pen"] * (1 - eq) * to_call
        if legal.get("check"):
            ev_call = max(ev_call, eq * realize * pot)
        best = max(ev_raise, ev_call, 0.0)
        self._dbg = {"eq": round(eq, 3), "ev_call": round(ev_call, 1), "ev_raise": round(ev_raise, 1), "realize": realize}
        if best == ev_raise and ev_raise > 0 and can_raise:
            return self._bet_action(obs, min(eff_total, target))
        if best == ev_call and ev_call > 0:
            return self._passive(obs, True)
        return self._passive(obs, False)

    def _covered(self, obs, live_opps) -> bool:
        """True if some live opponent can take our whole stack (carry stacks: we can bust)."""
        mine = obs["stack"] + obs.get("street_contrib", 0)
        return any(self._mp_stack(obs, s_) >= mine for s_ in live_opps)

    @staticmethod
    def _mp_stack(obs, seat) -> int:
        p = next((p for p in obs["players"] if p["seat"] == seat), None)
        return (p["stack"] + p.get("street_contrib", 0)) if p else 0

    def _soft(self, seat) -> bool:
        """Loose-passive / station-like player (calls a lot without raising, rarely folds to bets)."""
        st = self._mp(seat)
        return (st.get("vpip") - st.get("pfr") >= self.params["soft_gate"]) or st.get("fold_bet") <= self.params["soft_fb"]

    def _soft_present(self, seats) -> bool:
        return (not self.params["soft_gate"]) or any(self._soft(s_) for s_ in seats)

    def _top_share(self, w: np.ndarray, share: float, strength: np.ndarray | None = None) -> np.ndarray:
        """Keep (softly) the strongest `share` of weight in range w."""
        share = min(1.0, max(0.02, share))
        if share >= 0.999:
            return w
        s = core.PREFLOP_PCT if strength is None else strength
        order = np.argsort(-s)
        cw = np.cumsum(w[order])
        tot = cw[-1]
        if tot <= 0:
            return w
        k = np.searchsorted(cw, share * tot)
        k = min(len(order) - 1, k)
        thresh = s[order[k]]
        m = 1.0 / (1.0 + np.exp(-(s - thresh) / 0.03))
        return w * m

    def _contrib(self, obs, seat) -> int:
        for p in obs["players"]:
            if p["seat"] == seat:
                return p.get("street_contrib", 0)
        return 0

    def _is_ip_vs(self, obs, seat) -> bool:
        order = self._act_order(obs)
        me = obs["seat"]
        if me not in order or seat not in order:
            return False
        return order.index(me) > order.index(seat)

    def _is_ip(self, obs, live_opps) -> bool:
        order = self._act_order(obs)
        me = obs["seat"]
        return all(order.index(me) > order.index(s) for s in live_opps if s in order)

    # ------------------------------------------------------------------ postflop
    def _postflop(self, obs, hero, board, hist, live_opps, ranges):
        payout_deadline = perf_counter() + 0.65
        legal = obs["legal_actions"]
        pot = obs["pot"]
        to_call = obs["to_call"]
        stack = obs["stack"]
        my_contrib = obs.get("street_contrib", 0)
        eff_total = stack + my_contrib
        street = obs["street"]
        n = self.samples
        opp_r = [ranges[s] for s in live_opps]
        eq = core.equity(hero, board, opp_r, n=n, rng=self.rng)
        ip = self._is_ip(obs, live_opps)
        river = street == "river"
        multi = len(live_opps)
        realize = 1.0 if river else ((self.params["realize_ip"] if ip else self.params["realize_oop"]) + (0.03 if street == "turn" else 0.0) + self.params["post_real_shift"])
        if not river:
            realize -= self.params["multi_pen"] * (multi - 1)
            if eq < 0.3:
                realize *= 1.0 - self.params["low_eq_pen"] * (0.3 - eq) / 0.3
        strength = self._strength(board)
        # largest opp stack behind (for all-in sizing caps)
        opp_behind = max((p["stack"] + p.get("street_contrib", 0)) for p in obs["players"] if p["seat"] in live_opps)
        cap_total = min(eff_total, opp_behind)

        fold_rates = [self._mp(s).get("fold_bet") for s in live_opps]
        P = self.params
        covered = bool(P["bust_pen"]) and self._covered(obs, live_opps)

        def _split(st):
            # shrink the size-split fold rates toward this player's own overall fold rate
            fb0 = st.get("fold_bet")
            k_ = P["size_shrink"]
            fs_ = (st.x["fold_small"] + 0.9 * fb0 * k_) / (st.n["fold_small"] + k_)
            fg_ = (st.x["fold_big"] + 1.15 * fb0 * k_) / (st.n["fold_big"] + k_)
            return fs_, fg_, min(st.n["fold_small"], st.n["fold_big"])

        fold_sb = [_split(self._mp(s)) for s in live_opps]
        sts_ = [self._mp(s) for s in live_opps]

        def gate_ok(st):
            # use the size-split fold rates only when this player clearly folds more to big bets
            ns, ng = st.n["fold_small"], st.n["fold_big"]
            if ns < 3 or ng < 3:
                return False
            rs, rg = (st.x["fold_small"] + 0.5) / (ns + 1), (st.x["fold_big"] + 0.5) / (ng + 1)
            p_ = (st.x["fold_small"] + st.x["fold_big"] + 1) / (ns + ng + 2)
            se = math.sqrt(max(1e-6, p_ * (1 - p_) * (1 / ns + 1 / ng)))
            return (rg - rs) / se >= P["size_gate"]

        def fold_each(size_frac: float, raise_mult: float = 1.0) -> list:
            out = []
            for fb, (fs_, fg_, nmin), st_ in zip(fold_rates, fold_sb, sts_):
                if P["size_model"] >= 2 and gate_ok(st_):
                    f = (fs_ if size_frac <= SIZE_SPLIT else fg_) * raise_mult
                elif P["size_model"] == 1 and nmin >= P["size_min_n"]:
                    x = min(1.3, max(-0.3, (size_frac - 0.33) / 0.5))
                    f = (fs_ + (fg_ - fs_) * x) * raise_mult
                elif raise_mult != 1.0 and P["raise_model"]:
                    f = st_.get("fold_raise") * (P["fold_base"] + P["fold_slope"] * min(2.0, size_frac))
                else:
                    f = fb * raise_mult * (P["fold_base"] + P["fold_slope"] * min(2.0, size_frac))
                f *= P["river_fold"] if river else (P["turn_fold"] if street == "turn" else 1.0)
                out.append(min(0.92, max(0.0, f)))
            return out

        def fold_prob(size_frac: float, raise_mult: float = 1.0) -> float:
            # every opponent must fold
            pf = 1.0
            for f in fold_each(size_frac, raise_mult):
                pf *= f
            return pf

        def calling_ranges(f_each: float):
            # a caller keeps roughly the top (1 - f_each) of their range
            return [self._top_share(r, 1.0 - f_each, strength) for r in opp_r]

        options = []
        exact_inputs = []
        use_payouts = self.side_pots and obs.get("contributions") is not None and obs["button"] is not None
        locked = {p["seat"] for p in obs["players"] if p.get("all_in") or p["stack"] == 0}

        def offer(value, action, target, price, folds, scale, sample_ranges, draws, adjustment=0.0):
            options.append((value, action))
            if use_payouts:
                response = [0.0 if seat in locked else f for seat, f in zip(live_opps, folds)]
                exact_inputs.append((action, target, price, response, scale, sample_ranges, draws, adjustment))

        if to_call == 0:
            ev_check = eq * realize * pot
            if P["trap"] and eq > 0.5:
                # checking strong hands lets aggressive players behind bet into us
                order_ = self._act_order(obs)
                me_ = obs["seat"]
                after = [s for s in live_opps if s in order_ and me_ in order_ and order_.index(s) > order_.index(me_)]
                if after:
                    p_none = 1.0
                    for s in after:
                        p_none *= 1.0 - min(0.8, self._mp(s).get("aggr"))
                    ev_check += P["trap"] * (1.0 - p_none) * (eq - 0.5) * 0.6 * pot
            offer(ev_check, {"type": "check"}, my_contrib, obs["current_bet"],
                  [0.0] * multi, realize, opp_r, n, ev_check - eq * realize * pot)
            if legal.get("bet") or legal.get("raise"):
                base_fr = (0.25, 0.33, 0.5, 0.66, 0.8, 1.0) if P["fine_sizes"] else (0.33, 0.66, 1.0)
                if P["gated_mid"] and P["size_model"] >= 2 and any(gate_ok(st_) for st_ in sts_):
                    base_fr = tuple(sorted(set(base_fr) | {round(P["gated_mid"], 2)}))
                for frac in (base_fr + (1.5, 2.0) if max(fold_rates) < P["overbet"] else base_fr):
                    target = min(cap_total, max(obs["big_blind"], frac * pot))
                    real_frac = target / max(1, pot)
                    if target >= P["bet_jam"] * cap_total:
                        target = cap_total
                        real_frac = target / max(1, pot)
                    f_all = fold_prob(real_frac)
                    f_each = f_all ** (1.0 / multi)
                    called = calling_ranges(f_each)
                    draws = max(400, n // 2)
                    eq_c = core.equity(hero, board, called, n=draws, rng=self.rng)
                    # when called, future streets still play; shrink realisation modestly
                    rc = 1.0 if (river or target >= cap_total) else realize
                    if P["callers_mode"]:
                        f_is = fold_each(real_frac)
                        n_call = sum(1 - x for x in f_is) / max(1e-6, 1 - f_all)
                        n_call = min(float(multi), max(1.0, n_call))
                    else:
                        n_call = min(multi, 2)
                    ev = f_all * pot + (1 - f_all) * (eq_c * rc * (pot + target * (1 + n_call * P["call_mult"])) - target)
                    adjustment = 0.0
                    # small penalty for getting check-raised off equity (non-river)
                    if not river and eq_c < 0.5:
                        adjustment -= P["xr_penalty"] * pot
                    if P["bust_pen"] and target >= 0.9 * eff_total and covered:
                        adjustment -= P["bust_pen"] * (1 - f_all) * (1 - eq_c) * target
                    action = {"type": "bet", "amount": int(target)}
                    actual = self._bet_action(obs, int(target))["amount"]
                    exact_size = actual / max(1, pot)
                    offer(ev + adjustment, action, actual, actual, fold_each(exact_size), rc,
                          called, draws, adjustment)
                    if target >= cap_total:
                        break
        else:
            price_pot = pot + to_call
            if legal.get("call"):
                rc = 1.0 if (river or to_call >= stack) else realize
                if P["post_cheap"] and not river and to_call <= P["post_cheap"] * pot:
                    rc += P["post_cheap_bonus"]
                ev_call = eq * rc * price_pot - to_call
                adjustment = -P["bust_pen"] * (1 - eq) * to_call if to_call >= 0.9 * stack and covered else 0.0
                offer(ev_call + adjustment, {"type": "call"}, my_contrib + to_call,
                      obs["current_bet"], [0.0] * multi, rc, opp_r, n, adjustment)
            options.append((0.0, {"type": "fold"}))
            if legal.get("raise"):
                cur = obs["current_bet"]
                for mult in ((2.2, P["raise_mult"], 99.0) if P["small_raise"] else (P["raise_mult"], 99.0)):
                    target = min(cap_total, cur * mult + (pot - cur) * 0.3) if mult < 50 else cap_total
                    if target >= P["raise_jam"] * cap_total:
                        target = cap_total
                    invest = target - my_contrib
                    f_all = fold_prob(target / max(1, pot), self.params["raise_fold_mult"])
                    f_each = f_all ** (1.0 / multi)
                    called = calling_ranges(f_each)
                    draws = max(400, n // 2)
                    eq_c = core.equity(hero, board, called, n=draws, rng=self.rng)
                    rc = 1.0 if (river or target >= cap_total) else realize
                    final_pot = pot + invest + (target - cur)
                    ev = f_all * pot + (1 - f_all) * (eq_c * rc * final_pot - invest)
                    adjustment = (-P["bust_pen"] * (1 - f_all) * (1 - eq_c) * invest
                                  if target >= 0.9 * eff_total and covered else 0.0)
                    action = {"type": "raise", "amount": int(target)}
                    actual = self._bet_action(obs, int(target))["amount"]
                    exact_size = actual / max(1, pot)
                    offer(ev + adjustment, action, actual, actual, fold_each(exact_size, P["raise_fold_mult"]),
                          rc, called, draws, adjustment)
                    if target >= cap_total:
                        break
        if exact_inputs:
            payouts = ShowdownPayouts(obs, live_opps)
            if any(payouts.needs_correction(target, price) for _, target, price, *_ in exact_inputs):
                corrected = [(0.0, {"type": "fold"})] if to_call else []
                for action, target, price, folds, scale, sample_ranges, draws, adjustment in exact_inputs:
                    if action["type"] in AGGR:
                        mean_fold = math.prod(folds) ** (1 / multi)
                        sample_ranges = calling_ranges(mean_fold)
                    estimate = payouts.estimate(hero, board, sample_ranges, target, price, folds,
                                                scale, draws, self.rng, payout_deadline)
                    if estimate is None:
                        self.payout_fallbacks += 1
                        break
                    corrected.append((estimate + adjustment, action))
                else:
                    self.payout_decisions += 1
                    options = corrected
        options.sort(key=lambda o: -o[0])
        ev, act = options[0]
        if os.environ.get("APEX_TRACE"):
            self._dbg = {"eq": round(float(eq), 3), "multi": multi, "ip": ip,
                         "opts": [(round(float(e), 1), o["type"], o.get("amount", 0)) for e, o in options[:4]]}
        if act["type"] in ("bet", "raise"):
            return self._bet_action(obs, act["amount"])
        if act["type"] == "call":
            return self._passive(obs, True)
        if act["type"] == "check":
            return {"type": "check"}
        return self._passive(obs, False)


def make_bot(seed: int = 0, **kwargs):
    return Bot(seed=seed, **kwargs)
