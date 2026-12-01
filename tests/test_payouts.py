"""Targeted checks against the Bayou Poker Server engine."""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SERVER = Path(os.environ.get("POKER_SERVER_DIR", ROOT.parent.parent.parent / "ai-poker-server"))
sys.path[:0] = [str(ROOT / "apex"), str(SERVER)]

from app.engine import Card, PokerEngine, Suit
from apex_core import card_from_str, evaluate, showdown_scores, top_range
from client import Tracker, to_server
from payouts import HandContributions, ShowdownPayouts, settlement, showdown_returns


def engine_with_seats(count):
    engine = PokerEngine()
    for seat in range(count):
        assert engine.add_player(str(seat), str(seat))
    return engine


def test_public_ledger_uses_previous_streets():
    engine = engine_with_seats(3)
    engine.start_hand()
    ledger = HandContributions()
    assert sum(ledger.observe(engine.snapshot()).values()) == 30
    while engine.phase == "PREFLOP":
        pid = engine.current_turn
        action = "call" if engine.players[pid].bet < engine.current_bet else "check"
        assert engine.place_action(pid, action)["ok"]
    assert all(p.bet == 0 for p in engine.players.values())
    assert ledger.observe(engine.snapshot()) == {"0": 20, "1": 20, "2": 20}
    assert HandContributions().observe(engine.snapshot()) is None


def test_tracker_disables_raise_after_short_all_in():
    engine = engine_with_seats(4)
    engine.players["0"].stack = 80
    engine.start_hand()
    tracker = Tracker("3")
    tracker.absorb(engine.snapshot("3"))
    for pid, act, amount in [("3", "raise", 60), ("0", "raise", 80),
                             ("1", "call", 0), ("2", "call", 0)]:
        assert engine.place_action(pid, act, amount)["ok"]
        tracker.absorb(engine.snapshot("3"))
    state = engine.snapshot("3")
    assert state["current_turn"] == "3"
    obs = tracker.observation(state)
    assert obs["legal_actions"]["raise"] is None
    assert to_server({"type": "raise", "amount": 200}, obs)["action"] == "call"
    assert engine.place_action("3", "raise", 200)["ok"] is False


def test_settlement_refunds_unmatched_chips():
    totals = settlement({0: 120, 1: 100, 2: 15}, {0: 100, 1: 80, 2: 15}, {0: 200, 1: 80})
    assert totals == {0: 100, 1: 100, 2: 15}


def cards(labels):
    return [Card("23456789TJQKA".index(s[0]) + 2, Suit({
        "c": "clubs", "d": "diamonds", "h": "hearts", "s": "spades"
    }[s[1]])) for s in labels]


def check_against_engine(board, pockets, totals, folded, dealer):
    engine = engine_with_seats(len(pockets))
    engine.dealer_index = dealer
    engine.community_cards = cards(board)
    engine.pot = sum(totals)
    ranked = {}
    for seat, (hole, total) in enumerate(zip(pockets, totals)):
        player = engine.players[str(seat)]
        player.hole_cards = cards(hole)
        player.folded = seat in folded
        player.hand_contribution = total
        if not player.folded:
            ranked[seat] = evaluate(np.array([[card_from_str(s) for s in [*board, *hole]]]))
    engine._resolve_showdown()
    order = [*range(dealer + 1, len(pockets)), *range(dealer + 1)]
    expected = {int(pid): n for pid, n in engine.pending_payout.items()}
    for seat in ranked:
        actual = showdown_returns(dict(enumerate(totals)), ranked, seat, order)
        assert actual.tolist() == [expected.get(seat, 0)]


def test_short_stack_cannot_win_side_pot():
    check_against_engine(["2c","5d","8s","Jh","Kh"],
                         [["Ks","Kd"],["Jc","Js"],["Ad","As"],["4c","6d"]],
                         [35, 100, 100, 11], {3}, 1)


def test_odd_chip_goes_to_first_winner_clockwise_from_button():
    check_against_engine(["2c","3d","4s","5h","6c"],
                         [["Ah","Ad"],["Qh","Jc"],["8d","9d"]],
                         [20, 20, 1], {2}, 0)


def test_award_when_every_opponent_folds():
    totals = settlement({0: 20, 1: 20, 2: 20}, {0: 0, 1: 0, 2: 0}, {0: 100})
    assert totals == {0: 20, 1: 20, 2: 20}
    assert showdown_returns(totals, {0: np.array([1, 3])}, 0, [1, 2, 0]).tolist() == [60, 60]


def test_short_call_uses_only_committable_chips_and_preserves_all_in():
    obs = {"seat": 0, "button": 1, "contributions": {0: 10, 1: 70, 2: 28},
           "all_street_bets": {0: 0, 1: 60, 2: 18},
           "players": [{"seat": i, "stack": stack} for i, stack in enumerate((20, 100, 0))]}
    payouts = ShowdownPayouts(obs, [1, 2])
    targets = payouts.targets(20, 60, [1, 2])
    assert targets == {0: 20, 1: 60, 2: 18}
    assert settlement(payouts.contributions, payouts.bets, targets) == {0: 30, 1: 30, 2: 28}
    assert payouts.needs_correction(20, 60)


def test_strict_sampler_rejects_impossible_ranges():
    from apex_core import N_COMBOS, combo_index

    weights = np.zeros(N_COMBOS)
    weights[combo_index(card_from_str("As"), card_from_str("Ac"))] = 1
    hero = [card_from_str("Qs"), card_from_str("Jd")]
    assert showdown_scores(hero, [], [weights, weights], 500, strict=True) is None
    assert showdown_scores(hero, [], [top_range(0.3)], 500, strict=True) is not None
