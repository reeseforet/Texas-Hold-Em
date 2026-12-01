"""Side-pot settlement from the official server's public stack snapshots."""

from itertools import product
from math import prod
from time import perf_counter

import numpy as np

import apex_core as core


class HandContributions:
    """Recover whole-hand commitments from stacks observed during preflop."""

    def __init__(self):
        self.hand = None
        self.initial = None

    def observe(self, state):
        hand = (state.get("match_number"), state["hand_number"])
        if hand != self.hand:
            self.hand, self.initial = hand, None
        if state["phase"] not in ("PREFLOP", "FLOP", "TURN", "RIVER"):
            return None
        players = state["players"]
        if self.initial is None and state["phase"] == "PREFLOP":
            if sum(p["bet"] for p in players) == state["pot"]:
                self.initial = {p["id"]: p["stack"] + p["bet"] for p in players}
        if self.initial is None or self.initial.keys() != {p["id"] for p in players}:
            return None
        totals = {p["id"]: self.initial[p["id"]] - p["stack"] for p in players}
        if sum(totals.values()) != state["pot"] or any(totals[p["id"]] < p["bet"] for p in players):
            return None
        return totals


def settlement(contributions, street_bets, targets):
    """Project the new contributions after the official uncalled-bet refund."""
    final_bets = street_bets | targets
    second, high = sorted(final_bets, key=final_bets.get)[-2:]
    final_bets[high] = final_bets[second]
    return {seat: total + final_bets[seat] - street_bets[seat] for seat, total in contributions.items()}


def showdown_returns(contributions, scores, hero, order):
    """Hero's chip award on each board, including the server's odd-chip order."""
    if len(scores) == 1:
        return np.full(len(scores[hero]), sum(contributions.values()), dtype=np.int64)
    payout = np.zeros(len(scores[hero]), dtype=np.int64)
    previous = 0
    for level in sorted(set(contributions.values())):
        if level <= previous:
            continue
        layer = (level - previous) * sum(total >= level for total in contributions.values())
        previous = level
        if contributions[hero] < level:
            break
        eligible = [seat for seat in order if seat in scores and contributions[seat] >= level]
        ranks = np.array([scores[seat] for seat in eligible])
        winners = ranks == ranks.max(axis=0)
        shares = winners.sum(axis=0)
        hero_index = eligible.index(hero)
        odd_chip = winners[:hero_index].sum(axis=0) < layer % shares
        payout += winners[hero_index] * (layer // shares + odd_chip)
    return payout


class ShowdownPayouts:
    """V1's payout accounting with APEX's opponent ranges and showdown draws."""

    def __init__(self, observation, opponents):
        self.hero = observation["seat"]
        self.opponents = opponents
        self.contributions = observation["contributions"]
        self.bets = observation["all_street_bets"]
        self.room = {p["seat"]: p["stack"] + self.bets[p["seat"]] for p in observation["players"]}
        seats = sorted(self.bets)
        button = seats.index(observation["button"]) + 1
        self.order = seats[button:] + seats[:button]

    def targets(self, target, price, stayers):
        return {self.hero: min(self.room[self.hero], target)} | {
            seat: max(self.bets[seat], min(price, self.room[seat])) for seat in stayers
        }

    def needs_correction(self, target, price):
        targets = self.targets(target, price, self.opponents)
        totals = [self.contributions[seat] + bet - self.bets[seat] for seat, bet in targets.items()]
        if min(totals) != max(totals):
            return True
        final_street = sorted((self.bets | targets).values())
        return final_street[-1] > final_street[-2]

    def estimate(self, hero_cards, board, ranges, target, price, fold_rates, realize, samples, rng, deadline):
        if perf_counter() >= deadline:
            return None
        draws = core.showdown_scores(hero_cards, board, ranges, samples, rng, strict=True)
        if draws is None:
            return None
        hero_score, opponent_scores = draws
        scores = dict(zip(self.opponents, opponent_scores))
        choices = [((True, 1.0),) if f == 0 else ((False, f), (True, 1 - f)) for f in fold_rates]
        expected = 0.0
        for responses in product(*choices):
            if perf_counter() >= deadline:
                return None
            probability = prod(weight for _, weight in responses)
            if not probability:
                continue
            stayers = [seat for seat, (stays, _) in zip(self.opponents, responses) if stays]
            totals = settlement(self.contributions, self.bets, self.targets(target, price, stayers))
            paid = totals[self.hero] - self.contributions[self.hero]
            active_scores = {self.hero: hero_score} | {seat: scores[seat] for seat in stayers}
            award = showdown_returns(totals, active_scores, self.hero, self.order).mean()
            expected += probability * (award * (realize if stayers else 1.0) - paid)
        return float(expected)
