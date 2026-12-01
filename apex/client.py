"""APEX live client for the Bayou AI Poker Server (binaya07/ai-poker-server).

    python client.py PLAYER_ID [ws://HOST:8000/ws] [--name "Display Name"]

Joins the table, rebuilds a public action history from the state stream,
asks the APEX strategy for a decision (hard 3 s cap, server limit is 5 s),
and sends a legal action. Reconnects automatically with the same PLAYER_ID.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import os
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import websockets  # noqa: E402

from bot import Bot  # noqa: E402
from payouts import HandContributions  # noqa: E402

SUITS = {"clubs": "c", "diamonds": "d", "hearts": "h", "spades": "s"}
RANKS = {10: "T", 11: "J", 12: "Q", 13: "K", 14: "A"}
PHASE_STREET = {"PREFLOP": "preflop", "FLOP": "flop", "TURN": "turn", "RIVER": "river"}
DECISION_CAP_S = 3.0
MEMORY = Path(__file__).resolve().parent / "apex_memory.json"


def card_str(card) -> str | None:
    try:
        r, s = card["rank"], card["suit"]
        if r == "?" or s == "?":
            return None
        r = int(r)
        return (RANKS.get(r) or str(r)) + SUITS[s]
    except Exception:
        return None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Tracker:
    """Turns successive server snapshots into arena-style observations."""

    def __init__(self, me: str):
        self.me = me
        self.match = None
        self.hand = None
        self.history: list[dict] = []
        self.prev_last = None
        self.prev_phase = None
        self.street_bet = 0          # current bet on the street, for bet-vs-raise labelling
        self.ended_hands: set = set()
        self.seat_of: dict[str, int] = {}
        self.ledger = HandContributions()
        self.contributions = None
        self.acted_at = {}
        self.previous_price = 0

    def new_hand(self, state):
        self.hand = (state.get("match_number"), state.get("hand_number"))
        self.history = []
        self.shown = {}
        self.board = []
        self.prev_last = None
        self.street_bet = 0
        self.acted_at.clear()
        self.seat_of = {p["id"]: i for i, p in enumerate(state["players"])}
        sb, bb = state.get("small_blind_player"), state.get("big_blind_player")
        if sb in self.seat_of:
            self.history.append({"type": "post", "seat": self.seat_of[sb], "amount": state.get("small_blind", 0), "blind": "sb"})
        if bb in self.seat_of:
            self.history.append({"type": "post", "seat": self.seat_of[bb], "amount": state.get("big_blind", 0), "blind": "bb"})
        self.street_bet = state.get("big_blind", 0)

    def summary(self) -> dict:
        return {"public_history": list(self.history), "board": list(self.board),
                "showdown_hands": [{"seat": self.seat_of[pid], "cards": c} for pid, c in self.shown.items() if pid in self.seat_of],
                "_seat_ids": {i: pid for pid, i in self.seat_of.items()}}

    def absorb(self, state) -> dict | None:
        """Update history. Returns the finished hand's summary when a hand ends."""
        finished = None
        self.contributions = self.ledger.observe(state)
        key = (state.get("match_number"), state.get("hand_number"))
        phase = state.get("phase")
        la = state.get("last_action")
        if key == self.hand:
            b = [card_str(c) for c in state.get("community_cards", [])]
            if len(b) >= len(self.board) and all(b):
                self.board = b
            if phase == "SHOWDOWN" or (la and la.get("type") == "payout"):
                for p in state.get("players", []):
                    if p["id"] == self.me or p.get("folded"):
                        continue
                    cs = [card_str(c) for c in p.get("hole_cards", [])]
                    if len(cs) == 2 and all(cs):
                        self.shown[p["id"]] = cs
        if phase in PHASE_STREET and key != self.hand:
            if self.hand is not None and self.hand not in self.ended_hands and self.history:
                finished = self.summary()
                self.ended_hands.add(self.hand)
            self.new_hand(state)
            self.prev_phase = "PREFLOP"
            self.prev_last = la if (la and la.get("type") == "deal") else None
        if la and la != self.prev_last and self.hand == key:
            t = la.get("type")
            street = PHASE_STREET.get(self.prev_phase or phase, "preflop")
            pid = la.get("player")
            seat = self.seat_of.get(pid)
            if t in ("check", "call", "fold", "raise") and seat is not None:
                ev = {"type": "action", "street": street, "seat": seat, "pid": pid}
                if t == "raise":
                    target = int(la.get("target", 0))
                    ev["action"] = "bet" if self.street_bet == 0 else "raise"
                    ev["amount"] = target
                    self.street_bet = max(self.street_bet, target)
                else:
                    ev["action"] = t
                    ev["amount"] = int(la.get("amount", 0) or 0)
                self.history.append(ev)
                self.acted_at[pid] = ev["amount"] if t == "raise" else self.previous_price
            elif t == "payout" and self.hand not in self.ended_hands:
                finished = self.summary()
                self.ended_hands.add(self.hand)
        if phase != self.prev_phase and phase in PHASE_STREET and self.prev_phase in PHASE_STREET:
            if PHASE_STREET[phase] != PHASE_STREET[self.prev_phase]:
                self.street_bet = 0
                self.acted_at.clear()
        self.prev_last = la
        self.prev_phase = phase
        self.previous_price = int(state.get("current_bet", 0))
        return finished

    def observation(self, state) -> dict | None:
        players = state["players"]
        me_i = next((i for i, p in enumerate(players) if p["id"] == self.me), None)
        if me_i is None:
            return None
        me = players[me_i]
        hole = [card_str(c) for c in me.get("hole_cards", [])]
        if len(hole) != 2 or None in hole:
            return None
        board = [card_str(c) for c in state.get("community_cards", [])]
        board = [c for c in board if c]
        dealt = [i for i, p in enumerate(players) if p.get("hole_cards")]
        cur = int(state.get("current_bet", 0))
        bb = int(state.get("big_blind", 20))
        min_inc = int(state.get("minimum_raise", bb) or bb)
        my_bet, my_stack = int(me["bet"]), int(me["stack"])
        to_call = max(0, min(cur - my_bet, my_stack))
        max_to = my_bet + my_stack
        others_can_act = any((not players[i]["folded"]) and (not players[i]["all_in"]) and players[i]["stack"] > 0
                             for i in dealt if i != me_i)
        legal = {"fold": to_call > 0, "check": to_call == 0, "call": {"amount": to_call} if to_call > 0 else None,
                 "bet": None, "raise": None, "all_in": None, "to_call": to_call, "current_bet": cur}
        faced = self.acted_at.get(self.me, 0)
        reopened = not faced or cur - faced >= min_inc
        if max_to > cur and others_can_act and reopened:
            lo = min(max_to, cur + min_inc) if cur > 0 else min(max_to, max(bb, min_inc))
            opt = {"min": int(lo), "max": int(max_to)}
            if cur == 0:
                legal["bet"] = opt
            else:
                legal["raise"] = opt
        id_seat = {p["id"]: i for i, p in enumerate(players)}
        out_players = []
        for i in dealt:
            p = players[i]
            out_players.append({"seat": i, "pid": p["id"], "stack": int(p["stack"]), "folded": bool(p["folded"]),
                                "all_in": bool(p["all_in"]), "street_contrib": int(p["bet"]), "is_me": i == me_i,
                                "cards_in_hand": 2, "has_acted": True})
        contributions = None if self.contributions is None else {
            i: self.contributions[p["id"]] for i, p in enumerate(players)
        }
        phase = state.get("phase")
        return {
            "contributions": contributions,
            "all_street_bets": {i: int(p["bet"]) for i, p in enumerate(players)},
            "seat": me_i, "street": PHASE_STREET.get(phase, "preflop"), "board": board, "hole_cards": hole,
            "button": id_seat.get(state.get("dealer")), "small_blind_seat": id_seat.get(state.get("small_blind_player")),
            "big_blind_seat": id_seat.get(state.get("big_blind_player")), "small_blind": int(state.get("small_blind", 10)),
            "big_blind": bb, "pot": int(state.get("pot", 0)), "stack": my_stack, "street_contrib": my_bet,
            "to_call": to_call, "current_bet": cur, "num_players": len(dealt), "players": out_players,
            "legal_actions": legal, "action_history": list(self.history),
            "starting_stack_guess": int(state.get("starting_stack", 1000)),
        }


def to_server(action: dict, obs: dict) -> dict:
    t = action.get("type")
    legal = obs["legal_actions"]
    if t in ("bet", "raise", "allin", "all_in"):
        opt = legal.get("bet") or legal.get("raise")
        if opt:
            amt = opt["max"] if t in ("allin", "all_in") else int(action.get("amount", opt["min"]))
            amt = max(opt["min"], min(opt["max"], amt))
            return {"type": "action", "action": "raise", "amount": int(amt)}
        t = "call" if legal.get("call") else "check"
    if t == "call" and not legal.get("call"):
        t = "check"
    if t == "check" and not legal.get("check"):
        t = "fold"
    if t == "fold" and legal.get("check"):
        t = "check"  # never fold when checking is free
    return {"type": "action", "action": t, "amount": 0}


def fallback(obs: dict) -> dict:
    return {"type": "action", "action": "check" if obs["legal_actions"].get("check") else "fold", "amount": 0}


async def play(player_id: str, url: str, name: str, bot: Bot):
    tracker = Tracker(player_id)
    async with websockets.connect(url, max_size=2 ** 22, ping_interval=20) as ws:
        await ws.send(json.dumps({"type": "join", "player_id": player_id, "name": name}))
        log("joined as", player_id, "->", url)
        last_turn = None
        pending = False
        last_obs = None
        rejected_turn = None
        async for raw in ws:
            msg = json.loads(raw)
            mt = msg.get("type")
            if mt == "error":
                log("server error:", msg.get("message"))
                pending = False
                continue
            if mt == "action_result":
                pending = False
                if not msg["payload"].get("ok"):
                    log("REJECTED:", msg["payload"].get("error"))
                    if last_turn is not None and last_obs is not None:
                        rejected_turn, last_turn = last_turn, None
                        out = fallback(last_obs)
                        if last_obs["legal_actions"].get("call"):
                            out["action"] = "call"
                        await ws.send(json.dumps(out))
                        pending = True
                continue
            if mt != "state":
                continue
            state = msg["payload"]
            if tracker.match is not None and state.get("match_number") != tracker.match:
                log("new match", state.get("match_number"), "- keeping opponent memory")
            tracker.match = state.get("match_number")
            finished = tracker.absorb(state)
            if finished:
                try:
                    bot.on_hand_end(finished)
                    MEMORY.write_text(json.dumps(bot.model.to_json()))
                except Exception:
                    traceback.print_exc()
            if state.get("current_turn") != player_id or pending:
                continue
            turn = (state.get("match_number"), state.get("hand_number"), state.get("phase"), state.get("current_bet"),
                    tuple((p["id"], p["bet"], p["folded"], p["all_in"]) for p in state["players"]))
            if turn == last_turn or turn == rejected_turn:
                continue
            obs = tracker.observation(state)
            if obs is None:
                continue
            t0 = time.perf_counter()
            try:
                action = await asyncio.wait_for(asyncio.to_thread(bot.get_action, obs), DECISION_CAP_S)
                out = to_server(action, obs)
            except Exception as exc:
                log("decision fallback:", type(exc).__name__)
                out = fallback(obs)
            ms = (time.perf_counter() - t0) * 1000
            resolved = getattr(bot, "_payout_logged", 0) != bot.payout_decisions
            bot._payout_logged = bot.payout_decisions
            if getattr(bot, "fallbacks", 0) != getattr(bot, "_fb_logged", 0):
                bot._fb_logged = bot.fallbacks
                log(f"internal fallback #{bot.fallbacks}: {getattr(bot, 'last_error', '?')}")
            await ws.send(json.dumps(out))
            log(f"hand {state.get('hand_number')} {obs['street']:7s} {' '.join(obs['hole_cards'])} | {' '.join(obs['board']):14s} "
                f"pot={obs['pot']:5d} call={obs['to_call']:4d} -> {out['action']} {out.get('amount') or ''} ({ms:.0f} ms)"
                f"{' [side-pot scoring]' if resolved else ''}")
            last_turn, pending, last_obs = turn, True, obs


async def main_async(args):
    bot = Bot(seed=0, samples=int(os.environ.get("APEX_SAMPLES", 8000)),
              side_pots=args.policy == "side-pots")
    log("strategy", args.policy, "samples", bot.samples)
    if args.final:
        bot.params.update(Bot.FINAL_MODE)
        log("FINAL MODE: tighter preflop for a table of strong bots", Bot.FINAL_MODE)
    bot.on_match_start({})
    if MEMORY.exists() and not args.fresh:
        try:
            bot.model.load_json(json.loads(MEMORY.read_text()))
            log(f"loaded opponent memory for {len(bot.model.players)} players")
        except Exception:
            log("could not read opponent memory; starting fresh")
    delay = 1.0
    while True:
        try:
            await play(args.player_id, args.url, args.name or args.player_id, bot)
            delay = 1.0
        except websockets.exceptions.ConnectionClosed as exc:
            if exc.rcvd and exc.rcvd.code == 4001:
                log("player ID is already in use. Exiting.")
                return
            log(f"connection lost ({exc}); reconnecting in {delay:.0f}s")
        except (OSError, websockets.exceptions.WebSocketException) as exc:
            log(f"connection lost ({type(exc).__name__}: {exc}); reconnecting in {delay:.0f}s")
        await asyncio.sleep(delay)
        delay = min(10.0, delay * 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("player_id")
    ap.add_argument("url", nargs="?", default="ws://localhost:8000/ws")
    ap.add_argument("--name", default=None)
    ap.add_argument("--policy", choices=("apex", "side-pots"), default="apex",
                    help="stock APEX or APEX with exact postflop payout estimates")
    ap.add_argument("--fresh", action="store_true", help="ignore saved opponent memory")
    ap.add_argument("--final", action="store_true", help="final-table mode: no loose limping (use vs 5 strong bots)")
    args = ap.parse_args()
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
