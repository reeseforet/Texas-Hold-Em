"""Compare legal poker actions by their expected chip gain.

The baseline estimates a showdown without simulating future betting.
"""

from bisect import bisect_right
from itertools import accumulate, groupby
import math
import random
import time

from bot import FULL_DECK, best_hand, parse_card
from opponent_model import FOLD_PRIOR, class_strength, hand_class


# Each possible pair of hole cards and its starting-hand class.
COMBOS = []
for index, first in enumerate(FULL_DECK):
    for second in FULL_DECK[index + 1:]:
        COMBOS.append((first, second, hand_class(first, second)))


def _tightness(strength, size, fold_rate):
    """1 for the current range. Callers are stronger when the bet is larger.

    Hands below the threshold are almost never in the called sample. There
    are many more weak combos than strong ones, so a mild discount would
    leave the calling range unchanged. Players who rarely fold keep a wider
    calling range.
    """
    if size is None:
        return 1.0
    strength = max(0.0, min(1.0, strength))
    threshold = min(0.92, 0.38 + 0.24 * min(float(size), 2.5))
    threshold *= min(1.2, 0.55 + fold_rate)
    threshold = min(0.95, threshold)
    if strength < threshold:
        return 0.002
    span = max(1.0 - threshold, 0.05)
    return 0.35 + 0.65 * ((strength - threshold) / span)


def board_percentiles(hero, board, *, tied=True, deadline=None):
    """Each remaining combo's rank on this board, from 0 (worst) to 1 (best).

    Preflop there is no board, so the caller uses preflop class strength.
    """
    if len(board) < 3:
        return None
    dead = set(hero + board)
    combos = []
    scores = []
    for index, (first, second, _hand) in enumerate(COMBOS):
        if index % 16 == 0:
            check_deadline(deadline)
        if first in dead or second in dead:
            continue
        combos.append((first, second))
        scores.append(best_hand([first, second] + board))
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    last = max(len(order) - 1, 1)
    if not tied:
        return {combos[index]: rank / last for rank, index in enumerate(order)}
    result = {}
    start = 0
    for _, group in groupby(order, key=scores.__getitem__):
        indices = list(group)
        percentile = (start + (len(indices) - 1) / 2) / last
        result.update((combos[i], percentile) for i in indices)
        start += len(indices)
    return result


def _combo_table(hero, board, opponent_ids, model, size, percentiles, deadline=None):
    dead = set(hero + board)
    combos = [(first, second, hand) for first, second, hand in COMBOS if first not in dead and second not in dead]
    tables = []
    for player_id in opponent_ids:
        weights = []
        fold_rate = (FOLD_PRIOR if model is None else model.fold_to_bet(player_id)) if size is not None else 0
        for index, (first, second, hand) in enumerate(combos):
            if index % 128 == 0:
                check_deadline(deadline)
            weight = 1.0 if model is None else model.combo_weight(player_id, first, second)
            if size is not None:
                if percentiles is None:
                    strength = class_strength(hand)
                else:
                    strength = percentiles.get((first, second), class_strength(hand))
                weight *= _tightness(strength, size, fold_rate)
            weights.append(max(weight, 1e-12))
        tables.append(weights)
    return combos, tables


class DecisionBudgetExceeded(RuntimeError):
    pass


def check_deadline(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise DecisionBudgetExceeded


def joint_deals(combos, weights, trials, rng, *, deadline=None, stats=None):
    """Independent range proposals conditioned on no card overlap.

    Early rejection is equivalent to drawing all seats and rejecting the
    entire tuple. Accepted draws have unit weights, so sample ESS is their
    count. Deadline and proposal caps bound work for concentrated ranges.
    """
    tables = [list(accumulate(row)) for row in weights]
    masks = []
    card_bits = {card: 1 << i for i, card in enumerate(FULL_DECK)}
    for first, second, *_ in combos:
        masks.append(card_bits[first] | card_bits[second])
    accepted = proposals = 0
    try:
        while accepted < trials and proposals < max(100, 100 * trials):
            check_deadline(deadline)
            used = 0
            hands = []
            proposals += 1
            for table in tables:
                i = bisect_right(table, rng.random() * table[-1])
                mask = masks[i]
                if mask & used:
                    break
                hands.append(combos[i][:2])
                used |= mask
            else:
                accepted += 1
                yield hands
    finally:
        if stats is not None:
            stats.update(proposals=proposals, accepted=accepted, ess=accepted)


def sample_ranks(hero, board, opponent_ids, model=None, trials=250, time_limit=2.0, rng=None, size=None, percentiles=None, *,
                 tied=True, joint=False, deadline=None, stats=None, deal_hook=None):
    """One showdown ranking per completed trial. Hero key is 'hero'."""
    rng = rng or random.Random()
    opponents = [player_id for player_id in opponent_ids if player_id is not None]
    missing = 5 - len(board)
    dead = set(hero + board)
    pool = [card for card in FULL_DECK if card not in dead]
    while len(opponents) > 1 and len(opponents) * 2 + missing > len(pool):
        opponents.pop()
    if percentiles is None and size is not None:
        percentiles = board_percentiles(hero, board, tied=tied, deadline=deadline)
    combos, tables = _combo_table(hero, board, opponents, model, size, percentiles, deadline)
    started = time.perf_counter()
    results = []
    if joint:
        with_deadline = min(started + time_limit, deadline) if deadline is not None else started + time_limit
        deals = joint_deals(combos, tables, trials, rng, deadline=with_deadline, stats=stats)
        try:
            for hands in deals:
                used = dead.union(card for hand in hands for card in hand)
                full_board = list(board) + rng.sample([card for card in pool if card not in used], missing)
                ranks = {"hero": best_hand(list(hero) + full_board)}
                ranks.update((pid, best_hand(list(hand) + full_board)) for pid, hand in zip(opponents, hands))
                results.append(ranks)
                if deal_hook is not None:
                    deal_hook(hands)
        except DecisionBudgetExceeded:
            check_deadline(deadline)
        finally:
            deals.close()
        return results
    for _ in range(trials):
        check_deadline(deadline)
        if results and time.perf_counter() - started > time_limit:
            break
        available = set(pool)
        hands = {}
        failed = False
        for player_id, weights in zip(opponents, tables):
            picked = None
            for _attempt in range(30):
                first, second, _hand = rng.choices(combos, weights=weights, k=1)[0]
                if first in available and second in available:
                    picked = (first, second)
                    break
            if picked is None:
                failed = True
                break
            available.remove(picked[0])
            available.remove(picked[1])
            hands[player_id] = picked
        if failed:
            continue
        rest = [card for card in pool if card in available]
        rng.shuffle(rest)
        full_board = list(board) + rest[:missing]
        ranks = {"hero": best_hand(list(hero) + full_board)}
        for player_id, hand in hands.items():
            ranks[player_id] = best_hand([hand[0], hand[1]] + full_board)
        results.append(ranks)
    return results


def pot_share(state_cards, opponent_ids, model=None, trials=250, time_limit=2.0, rng=None, action=None, size=None):
    """Our share of the pot, in [0, 1], using weighted opponent ranges."""
    hero, board = state_cards
    if action == "call" and size is None:
        size = 1.0
    ranks = sample_ranks(hero, board, opponent_ids, model, trials, time_limit, rng, size)
    if not ranks:
        return 0.0, 0
    total = 0.0
    for row in ranks:
        mine = row["hero"]
        others = [rank for player_id, rank in row.items() if player_id != "hero"]
        best = max([mine] + others) if others else mine
        if mine == best:
            winners = 1 + sum(rank == mine for rank in others)
            total += 1 / winners
    return total / len(ranks), len(ranks)


def _me(state, hero_id):
    return next(player for player in state["players"] if player["id"] == hero_id)


def _live(state, hero_id):
    return [player for player in state["players"] if player["id"] != hero_id and not player.get("folded")]


def raise_targets(state, me):
    """Total street bets that satisfy the server's minimum and stack cap."""
    current = int(state.get("current_bet", 0))
    minimum = int(state.get("minimum_raise", state.get("big_blind", 20)))
    pot = int(state.get("pot", 0))
    ceiling = int(me["bet"] + me["stack"])
    if ceiling <= current:
        return []
    targets = set()
    minimum_target = current + minimum
    if minimum_target < ceiling:
        targets.add(minimum_target)
    for fraction in (0.5, 1.0):
        extra = max(minimum, int(pot * fraction))
        target = current + extra
        if minimum_target <= target < ceiling:
            targets.add(target)
    if ceiling > current:
        targets.add(ceiling)
    legal = []
    for target in sorted(targets):
        extra = target - current
        all_in = target == ceiling
        if extra >= minimum or all_in:
            legal.append(target)
    return legal


def sized_fold_probability(base, size, observed=False):
    """Fold chance for a bet of `size` pots. Stays near the measured rate.

    A bigger bet folds a few more hands. It cannot turn a 27% folder into
    someone who folds 80% of the time.
    """
    tilt = 0.65 + 0.55 * min(max(float(size), 0.0), 1.5)
    return min(0.62, max(0 if observed else 0.05, base * tilt))


def fold_product(model, opponents, size):
    """Chance every listed opponent folds. Missing history uses the population prior."""
    if not opponents:
        return 0.0
    product = 1.0
    for player_id in opponents:
        base = FOLD_PRIOR if model is None else model.fold_to_bet(player_id)
        product *= sized_fold_probability(base, size)
    return product


def _layer_payout(contributions, ranks):
    """Award each contribution layer to the best eligible hand. Chips are floats."""
    payout = {player_id: 0.0 for player_id in contributions}
    previous = 0.0
    for level in sorted(set(contributions.values())):
        if level <= previous:
            continue
        contributors = [player_id for player_id, amount in contributions.items() if amount >= level - 1e-9]
        layer = (level - previous) * len(contributors)
        best = max(ranks[player_id] for player_id in contributors)
        winners = [player_id for player_id in contributors if ranks[player_id] == best]
        share = layer / len(winners)
        for player_id in winners:
            payout[player_id] += share
        previous = level
    return payout


def showdown_change(pot, hero_id, committed, finals, ranks, hero_paid):
    """Chips added to hero's stack at showdown.

    `committed` is the street bets already in the pot for players who stay in.
    `finals` is each stayer's street bet after this action, with the uncalled
    part of our raise already removed. `hero_paid` is only the new chips that
    are not returned.
    """
    if hero_id not in finals:
        return -hero_paid
    dead = max(0.0, pot - committed)
    side = _layer_payout(finals, ranks)[hero_id]
    best = max(ranks[player_id] for player_id in finals)
    winners = [player_id for player_id in finals if ranks[player_id] == best]
    main = dead / len(winners) if hero_id in winners else 0.0
    return main + side - hero_paid


class HandContributions:
    """Recover commitments using preflop stacks and public street bets.

    A connection that first sees a postflop snapshot lacks the starting
    stacks. Wait until the next preflop before exposing an exact ledger.
    """
    def __init__(self):
        self.hand = None
        self.initial = None

    def observe(self, state):
        if state["hand_number"] != self.hand:
            self.hand = state["hand_number"]
            self.initial = None
        if state["phase"] in ("WAITING", "SHOWDOWN"):
            return None
        seats = state["players"]
        if self.initial is None and state["phase"] == "PREFLOP":
            if sum(p["bet"] for p in seats) == state["pot"]:
                self.initial = {p["id"]: p["stack"] + p["bet"] for p in seats}
        if self.initial is None or set(self.initial) != {p["id"] for p in seats}:
            return None
        totals = {p["id"]: self.initial[p["id"]] - p["stack"] for p in seats}
        if sum(totals.values()) != state["pot"] or any(totals[p["id"]] < p["bet"] for p in seats):
            return None
        return totals


def has_reconciled_contributions(state):
    """Validate the public ledger and street price before using exact payouts."""
    if state.get("phase") not in ("PREFLOP", "FLOP", "TURN", "RIVER"):
        return False
    seats = state["players"]
    prior = state.get("contributions")
    street = {p["id"]: p["bet"] for p in seats}
    if (not isinstance(prior, dict) or len(street) != len(seats) or len(street) < 2
            or state.get("dealer") not in street or prior.keys() != street.keys()):
        return False
    if any(type(bet) is not int or type(prior[pid]) is not int or not 0 <= bet <= prior[pid]
           for pid, bet in street.items()):
        return False
    if sum(prior.values()) != state["pot"]:
        return False
    high = max(street.values())
    if state["phase"] == "PREFLOP":
        if prior != street:
            return False
        high = max(high, state["big_blind"])
    return state["current_bet"] == high and state["minimum_raise"] >= state["big_blind"]


def preflop_change(contributions, ranks, hero, paid, order):
    """Net chips from engine-style contribution layers, including folded money."""
    if len(ranks) == 1:
        return sum(contributions.values()) - paid
    payout = previous = 0
    for level in sorted(set(contributions.values())):
        eligible = [pid for pid in ranks if contributions[pid] >= level]
        if hero in eligible:
            best = max(ranks[pid] for pid in eligible)
            winners = [pid for pid in order if pid in eligible and ranks[pid] == best]
            if hero in winners:
                layer = (level-previous)*sum(v >= level for v in contributions.values())
                share, odd = divmod(layer,len(winners))
                payout += share + (winners.index(hero)<odd)
        previous = level
    return payout-paid


def _expectation(samples, pot, hero_id, players, fold_ps, finals_if_call, hero_bet, hero_cap, preflop=None, *, ledger=None, deadline=None, trial_values=None):
    """Average stack change over independent fold/call subsets and sampled hands."""
    if not samples or not players and hero_cap == hero_bet:
        return 0.0
    total = 0.0
    count = len(players)
    masks = range(1 << count)
    if all(p in (0,1) for p in fold_ps):
        masks = (sum(1 << i for i,p in enumerate(fold_ps) if not p),)
    for mask in masks:
        check_deadline(deadline)
        probability = 1.0
        stayers = []
        for index, player in enumerate(players):
            if mask >> index & 1:
                probability *= 1.0 - fold_ps[index]
                stayers.append(player)
            else:
                probability *= fold_ps[index]
        if probability <= 0.0:
            continue
        committed = float(hero_bet)
        finals = {}
        for player in stayers:
            finals[player["id"]] = finals_if_call[player["id"]]
            committed += int(player["bet"])
        others = list(finals.values())
        hero_final = min(hero_cap, max(others)) if others else hero_bet
        finals[hero_id] = hero_final
        paid = max(0.0, hero_final - hero_bet)
        change = 0.0
        if ledger is not None:
            prior, street, order = ledger
            street_final = {**street, **finals, hero_id: hero_cap}
            top, second = sorted(street_final, key=street_final.get, reverse=True)[:2]
            street_final[top] = street_final[second]
            totals = {pid: prior[pid] + bet - street[pid] for pid, bet in street_final.items()}
            net_paid = street_final[hero_id] - hero_bet
        for index, ranks in enumerate(samples):
            if index % 16 == 0:
                check_deadline(deadline)
            mapped = {hero_id: ranks["hero"]}
            for player in stayers:
                mapped[player["id"]] = ranks[player["id"]]
            if ledger is not None:
                value = preflop_change(totals, mapped, hero_id, net_paid, order)
            elif preflop is None:
                value = showdown_change(pot, hero_id, committed, finals, mapped, paid)
            else:
                original, order = preflop
                totals = {**original, **finals}
                totals[hero_id] = max(hero_bet, hero_cap)
                # Refund chips that nobody matched. Folded bets still count.
                top, second = sorted(totals, key=totals.get, reverse=True)[:2]
                excess = totals[top] - totals[second]
                totals[top] -= excess
                value = preflop_change(totals, mapped, hero_id, totals[hero_id]-hero_bet, order)
            change += value
            if trial_values is not None:
                trial_values[index] += probability * value
        total += probability * (change / len(samples))
    return total


def choose(state, model, hero_id, trials=300, rng=None, time_limit=1.5, *, experiment=None,
           corrections=(), deadline=None, shared_seed=None, response_slope=3.0,
           controlled=None, include_trial_values=False, allow_raise=True,
           response_profiles=None, tail_weight=0., respect_legacy_time_limit=False):
    started = time.perf_counter()
    me = _me(state, hero_id)
    hero = [parse_card(card) for card in me["hole_cards"]]
    board = []
    for card in state.get("community_cards") or state.get("board") or []:
        if card.get("label") not in (None, "??"):
            board.append(parse_card(card))
    players = _live(state, hero_id)
    if "payout" in corrections:
        # A player who joined mid-hand has no cards and cannot win a pot.
        players = [p for p in players if p.get("hole_cards", True)]
    opponent_ids = [player["id"] for player in players]
    pot = int(state.get("pot", 0))
    current = int(state.get("current_bet", 0))
    hero_bet = int(me["bet"])
    to_call = min(max(0, current - hero_bet), int(me["stack"]))
    tied = "ties" in corrections
    if controlled is not None and "percentiles" in controlled:
        percentiles = controlled["percentiles"]
    else:
        percentiles = board_percentiles(hero, board, tied=tied, deadline=deadline)
        if controlled is not None:
            controlled["percentiles"] = percentiles
    check_deadline(deadline)
    trial_stats = []
    sampled_hands = []
    coherent = 'response' in corrections
    if coherent and controlled is not None:
        raise ValueError('Controlled streams currently cover the one-step policies')
    if coherent and 'joint' not in corrections:
        raise ValueError('Coherent response requires joint sampling')

    def sample(size):
        stats = {}
        if controlled is not None:
            # Each distribution owns a persistent stream. Extending one
            # candidate cannot advance the random stream of another.
            streams = controlled.setdefault("streams", {})
            if size not in streams:
                streams[size] = (random.Random(controlled["seed"]), [])
            stream, rows = streams[size]
        else:
            stream = random.Random(shared_seed) if shared_seed is not None else rng
            rows = []
        # The legacy sampler can reject a trial. Count attempted samples as
        # well as completed rows so an 80-trial pilot stays identical.
        attempted = controlled.setdefault("attempted", {}) if controlled is not None else {}
        before = attempted.get(size, 0)
        extra = max(0, trials-before)
        if extra:
            rows.extend(sample_ranks(
                hero, board, opponent_ids, model, trials=extra, time_limit=remaining(),
                rng=stream, size=size, percentiles=percentiles, tied=tied,
                joint="joint" in corrections, deadline=deadline, stats=stats,
                deal_hook=sampled_hands.append if coherent and size is None else None,
            ))
            attempted[size] = trials
        if stats:
            trial_stats.append(stats)
        if not rows and "joint" in corrections:
            raise DecisionBudgetExceeded("No compatible draws within the proposal budget")
        return rows

    def remaining():
        return max(0.05, time_limit - (time.perf_counter() - started))

    equity_samples = sample(None)
    equity = 0.0
    if equity_samples:
        for ranks in equity_samples:
            mine = ranks["hero"]
            others = [rank for player_id, rank in ranks.items() if player_id != "hero"]
            best = max([mine] + others) if others else mine
            if mine == best:
                equity += 1 / (1 + sum(rank == mine for rank in others))
        equity /= len(equity_samples)

    fold_rates = {}
    for player in players:
        if int(player.get("stack", 0)) <= 0 or player.get("all_in"):
            fold_rates[player["id"]] = 0.0
        elif model is None:
            fold_rates[player["id"]] = FOLD_PRIOR
        else:
            fold_rates[player["id"]] = model.fold_to_bet(player["id"])

    exact = None
    if experiment == "preflop-payout" and state["phase"] == "PREFLOP":
        original = {p["id"]:p["bet"] for p in state["players"]}
        if sum(original.values()) == pot and len(original) >= 2:
            seats = list(original)
            dealer = state.get("dealer")
            split = seats.index(dealer)+1 if dealer in seats else 0
            exact = original,seats[split:]+seats[:split]
    ledger = None
    if "payout" in corrections:
        street = {p["id"]: int(p["bet"]) for p in state["players"]}
        prior = state.get("contributions")
        if prior is None and state["phase"] == "PREFLOP":
            prior = street
        if (prior is not None and prior.keys() == street.keys()
                and sum(prior.values()) == pot and len(street) >= 2
                and all(prior[pid] >= bet for pid, bet in street.items())):
            seats = list(street)
            dealer = state.get("dealer")
            split = seats.index(dealer) + 1 if dealer in seats else 0
            ledger = (prior, street, seats[split:] + seats[:split])
    response_rng = random.Random(shared_seed if shared_seed is not None else 0)
    response_draws = [[response_rng.random() for _ in players] for _ in sampled_hands]
    strengths = [
        [percentiles.get(tuple(hand), .5) if percentiles is not None else class_strength(hand_class(*hand))
         for hand in hands]
        for hands in sampled_hands
    ]

    trial_values = {}
    response_scores = {}
    player_ids = [p["id"] for p in state["players"]]
    late_ids = set()
    if state.get("dealer") in player_ids:
        offset = player_ids.index(state["dealer"])
        late_ids = {player_ids[offset],player_ids[offset-1]}

    def regime_value(samples, folds, finals, cap, key, style=None):
        if not coherent:
            values = [0.] * len(samples) if include_trial_values else None
            if values is not None:
                trial_values[key] = values
            return _expectation(samples, pot, hero_id, players, folds, finals, hero_bet, cap, exact,
                                ledger=ledger, deadline=deadline, trial_values=values)
        # A single sampled holding drives both the response and any showdown.
        # Reusing the deal and uniform draws makes action comparisons paired.
        counts = [0] * len(players)
        masks = {}
        for index, row in enumerate(samples):
            if index % 16 == 0:
                check_deadline(deadline)
            stay = []
            for i, (player, base) in enumerate(zip(players, folds)):
                if not base:
                    stay.append(i)
                    continue
                if style is None:
                    odds = base / (1 - base)
                    odds *= math.exp(response_slope * (.5 - strengths[index][i]))
                    probability = odds / (1 + odds)
                else:
                    from response_models import fold_probability
                    pid = player["id"]
                    size = max(0,finals[pid]-player["bet"])/max(pot,1)
                    probability = fold_probability(style,size,strengths[index][i],
                                                   fold_rates[pid],len(players)+1,pid in late_ids)
                if response_draws[index][i] < probability:
                    counts[i] += 1
                else:
                    stay.append(i)
            masks.setdefault(tuple(stay), []).append(row)
        responses[key] = {pid: n / len(samples) for pid, n in zip(opponent_ids, counts)}
        total = 0.0
        for stay, rows in masks.items():
            forced = [float(i not in stay) for i in range(len(players))]
            total += len(rows) * _expectation(rows, pot, hero_id, players, forced, finals, hero_bet,
                                               cap, exact, ledger=ledger, deadline=deadline)
        return total / len(samples)

    def expected(samples, folds, finals, cap, key):
        if not response_profiles or not any(folds):
            return regime_value(samples,folds,finals,cap,key)
        from response_models import lower_tail
        values,weights = [],[]
        predicted = dict.fromkeys(opponent_ids,0.)
        for style,weight in response_profiles:
            check_deadline(deadline)
            values.append(regime_value(samples,folds,finals,cap,key,style))
            weights.append(weight)
            for pid,probability in responses[key].items():
                predicted[pid] += weight*probability
        value = sum(x*w for x,w in zip(values,weights))
        response_scores[key] = tail_weight*(lower_tail(values,weights)-value)
        responses[key] = predicted
        return value

    options = []
    responses = {}
    if to_call == 0:
        value = equity * pot
        if ledger is not None:
            finals = {p["id"]: p["bet"] for p in players}
            value = expected(equity_samples, [0] * len(players), finals, hero_bet, "check:0")
        elif include_trial_values:
            trial_values["check:0"] = [
                pot / sum(rank == row["hero"] for rank in row.values())
                if row["hero"] == max(row.values()) else 0. for row in equity_samples
            ]
        options.append(("check", 0, value))
    else:
        options.append(("fold", 0, 0.0))
        if include_trial_values:
            trial_values["fold:0"] = [0.] * len(equity_samples)
        call_finals = {}
        for player in players:
            call_finals[player["id"]] = min(current, int(player["bet"]) + int(player["stack"]))
        call_folds = []
        for player in players:
            added = max(0, current - int(player["bet"]))
            size = added / max(pot, 1)
            if int(player.get("stack", 0)) <= 0 or player.get("all_in") or added <= 0:
                call_folds.append(0.0)
            else:
                call_folds.append(0.0 if experiment == "always-call" else
                                  sized_fold_probability(fold_rates[player["id"]], size, experiment == "observed-folds"))
        responses["call:0"] = dict(zip(opponent_ids, call_folds))
        options.append((
            "call", 0,
            expected(equity_samples, call_folds, call_finals,
                     hero_bet+to_call if exact or {'payout','short-call'}.intersection(corrections) else current, "call:0"),
        ))

    can_raise = any(int(player.get("stack", 0)) > 0 and not player.get("all_in") for player in players)
    targets = raise_targets(state, me) if allow_raise and can_raise and to_call < int(me["stack"]) else []
    if experiment == "deep-shove" and state["phase"] == "PREFLOP":
        bb = state.get("big_blind", 20)
        if me["stack"] >= 30*bb and me["stack"] > 4*pot:
            targets = [t for t in targets if t != me["bet"]+me["stack"]]
    sample_cache = {}
    for target in targets:
        check_deadline(deadline)
        if (deadline is None or respect_legacy_time_limit) and time.perf_counter() - started > time_limit and sample_cache:
            break
        risk = max(0, target - hero_bet)
        size = risk / max(pot, 1)
        key = round(size, 1)
        if experiment == "always-call" or coherent:
            sample_cache[key] = equity_samples
        if key not in sample_cache:
            sample_cache[key] = sample(size)
        samples = sample_cache[key] or equity_samples
        finals = {}
        folds = []
        for player in players:
            room = int(player["bet"]) + int(player["stack"])
            finals[player["id"]] = min(target, room)
            added = max(0, finals[player["id"]] - int(player["bet"]))
            if int(player.get("stack", 0)) <= 0 or player.get("all_in"):
                folds.append(0.0)
            else:
                folds.append(0.0 if experiment == "always-call" else
                             sized_fold_probability(fold_rates[player["id"]], added / max(pot, 1),
                                                    experiment == "observed-folds"))
        responses[f"raise:{target}"] = dict(zip(opponent_ids, folds))
        value = expected(samples, folds, finals, target, f"raise:{target}")
        options.append(("raise", int(target), value))

    def score(item):
        action, target, value = item
        additional = min(me["stack"],max(0,target-hero_bet)) if action=="raise" else (
            to_call if action=="call" else 0)
        if experiment == "realization" and state["phase"] in ("PREFLOP","FLOP","TURN"):
            effective = max((p["stack"] for p in players),default=0)
            if min(me["stack"],effective)>additional:
                value -= .12*max(0,value+additional) if action in ("call","raise") else 0
        if experiment == "position" and state["phase"] == "PREFLOP" and action in ("call","raise"):
            seats = [p["id"] for p in state["players"] if not p.get("folded")]
            dealer = state.get("dealer")
            if dealer in seats:
                distance = (seats.index(hero_id)-seats.index(dealer)-1)%len(seats)
                value -= .15*additional*(1-distance/max(1,len(seats)-1))
        if experiment == "sizing" and action == "call" and state["phase"] != "PREFLOP":
            # Penalize marginal deep-stack overbet calls. Do not tax a short
            # all-in call that already realizes its showdown equity.
            callable_stack = max((p["stack"] for p in players),default=0)
            if additional < min(me["stack"],callable_stack) and additional > .6*pot:
                value -= .10*additional
        if experiment == "survival":
            value -= .25*additional**2/max(1,me["stack"])
        return value + response_scores.get(f"{action}:{target}",0.)
    action, amount, value = max(options, key=lambda item: (score(item), -item[1]))
    return action, amount, {
        "equity": round(equity, 3),
        "trials": len(equity_samples),
        "ev": round(value, 1),
        "options": [(name, chips, round(ev, 1)) for name, chips, ev in options],
        "scores": [(row[0],row[1],round(score(row),2)) for row in options],
        "responses": responses,
        "accounting": "contributions" if ledger is not None else "approximate",
        "sampling": trial_stats,
        "trial_values": trial_values,
        "fold_rates": {player_id: round(rate, 3) for player_id, rate in fold_rates.items()},
    }
