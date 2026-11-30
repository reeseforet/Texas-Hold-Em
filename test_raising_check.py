from strategy import calculate_raise_amount, should_raise, decide_action
from betting_tracker import BettingTracker


def run_tests():
    # 1. Normal raise
    r1 = calculate_raise_amount(
        my_bet=0, my_stack=1000, highest_bet=20, big_blind=20
    )
    assert r1 == 60, f"Expected 60, got {r1}"
    assert isinstance(r1, int), "Raise amount should be an int"

    # 2. Cannot raise when can_raise is False
    r2 = calculate_raise_amount(
        my_bet=20, my_stack=500, highest_bet=40, big_blind=20, can_raise=False
    )
    assert r2 is None, f"Expected None when can_raise=False, got {r2}"

    # 3. Short stack (cannot even match highest_bet)
    r3 = calculate_raise_amount(
        my_bet=20, my_stack=10, highest_bet=40, big_blind=20
    )
    assert r3 is None, f"Expected None when short stack < highest_bet, got {r3}"

    # 4. Short all-in raise (can match highest_bet, less than min raise)
    r4 = calculate_raise_amount(
        my_bet=20, my_stack=25, highest_bet=40, big_blind=20, minimum_raise=20
    )
    assert r4 == 45, f"Expected 45 (all-in), got {r4}"

    # 5. Tracker: short raise after we acted shouldn't allow re-raise
    tracker = BettingTracker()
    tracker.update({
        "hand_number": 1,
        "phase": "FLOP",
        "big_blind": 20,
        "players": [{"bet": 0}, {"bet": 0}],
        "last_action": None,
    })
    tracker.record_our_action("check")
    info = tracker.update({
        "hand_number": 1,
        "phase": "FLOP",
        "big_blind": 20,
        "players": [{"bet": 0}, {"bet": 10}],  # short bet < 20
        "last_action": {"type": "raise"},
    })
    assert info["can_raise"] is False, "Expected can_raise=False after short raise"

    # 6. Equity threshold check
    assert should_raise(0.80, threshold=0.75) is True
    assert should_raise(0.50, threshold=0.75) is False

    # 7. Check decide_action behavior
    assert decide_action(100, 0, 0.2) == "check"
    assert decide_action(100, 20, 0.8) == "call"
    assert decide_action(100, 80, 0.1) == "fold"

    print("ALL RAISING & TRACKER TESTS PASSED!")


if __name__ == "__main__":
    run_tests()