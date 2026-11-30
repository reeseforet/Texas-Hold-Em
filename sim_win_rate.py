import random
from hand_evaluator import best_hand
from strategy import decide_action, should_raise, calculate_raise_amount

RANKS = list(range(2, 15))
SUITS = ["spades", "hearts", "diamonds", "clubs"]
DECK = [{"rank": r, "suit": s} for r in RANKS for s in SUITS]


def draw_cards(deck, count):
    cards = random.sample(deck, count)
    used = {(c["rank"], c["suit"]) for c in cards}
    remaining = [c for c in deck if (c["rank"], c["suit"]) not in used]
    return cards, remaining


def bot_move(hole, board, pot, to_call, stack, my_bet, big_blind, mode="ev_raise"):
    # Simple fast equity estimate using random rollouts
    needed_board = 5 - len(board)
    used_cards = {(c["rank"], c["suit"]) for c in hole + board}
    pool = [c for c in DECK if (c["rank"], c["suit"]) not in used_cards]

    wins = 0
    trials = 60  # fast enough for 500 hands in a couple seconds
    for _ in range(trials):
        opp_hole = random.sample(pool, 2)
        opp_used = used_cards | {(c["rank"], c["suit"]) for c in opp_hole}
        rem_pool = [c for c in DECK if (c["rank"], c["suit"]) not in opp_used]
        extra_board = random.sample(rem_pool, needed_board) if needed_board > 0 else []
        full_board = board + extra_board

        my_score = best_hand(hole + full_board)
        opp_score = best_hand(opp_hole + full_board)
        if my_score > opp_score:
            wins += 1
        elif my_score == opp_score:
            wins += 0.5

    equity = wins / trials

    if mode == "always_call":
        return "call", to_call

    if mode == "ev_only":
        return decide_action(pot, to_call, equity), to_call

    # mode == "ev_raise": EV call/fold/check + legal raise when strong
    if to_call > 0 and should_raise(equity, threshold=0.72):
        raise_to = calculate_raise_amount(
            my_bet=my_bet,
            my_stack=stack,
            highest_bet=my_bet + to_call,
            big_blind=big_blind,
        )
        if raise_to is not None:
            return "raise", raise_to

    return decide_action(pot, to_call, equity), to_call


def simulate_match(hands=500, big_blind=20, opp_mode="always_call"):
    bot_chips = 0
    bot_wins = 0
    bot_ties = 0

    for _ in range(hands):
        deck = DECK[:]
        p1, deck = draw_cards(deck, 2)
        p2, deck = draw_cards(deck, 2)
        board, _ = draw_cards(deck, 5)

        pot = big_blind * 2  # blinds
        to_call = big_blind // 2
        stack = 1000
        my_bet = big_blind // 2

        move, amt = bot_move(p1, board, pot, to_call, stack, my_bet, big_blind, mode="ev_raise")
        opp_move, _ = bot_move(p2, board, pot, to_call, stack, my_bet, big_blind, mode=opp_mode)

        if move == "fold" and opp_move != "fold":
            bot_chips -= my_bet
            continue
        if opp_move == "fold" and move != "fold":
            bot_chips += pot - my_bet
            bot_wins += 1
            continue

        added = 0
        if move == "call":
            added = min(to_call, stack)
        elif move == "raise":
            added = min(max(to_call, amt - my_bet), stack)

        total_pot = pot + added
        s1 = best_hand(p1 + board)
        s2 = best_hand(p2 + board)

        if s1 > s2:
            bot_chips += total_pot - (my_bet + added)
            bot_wins += 1
        elif s1 == s2:
            bot_ties += 1
        else:
            bot_chips -= (my_bet + added)

    win_rate = (bot_wins / hands) * 100
    bb_per_100 = (bot_chips / big_blind) / (hands / 100)
    print(f"vs {opp_mode} ({hands} hands): Win={win_rate:.1f}%, Ties={bot_ties}, NetChips={bot_chips}, BB/100={bb_per_100:.2f}")


if __name__ == "__main__":
    random.seed(42)
    simulate_match(hands=500, opp_mode="always_call")
    simulate_match(hands=500, opp_mode="ev_only")