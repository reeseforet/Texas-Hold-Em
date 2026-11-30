"""Corrected Learned V1 payout accounting for the official engine."""

from ev import DecisionBudgetExceeded, choose, has_reconciled_contributions


def conservative_action(state, hero):
    seat = next(p for p in state["players"] if p["id"] == hero)
    return ("check" if seat["bet"] == state["current_bet"] else "fold", 0)


def evaluate(state, model, hero, *, can_raise=True, **kwargs):
    """Return a move, regular EV details, and a fallback reason if applicable."""
    if not has_reconciled_contributions(state):
        reason = "unreconciled-ledger"
    elif model is None:
        reason = "model-unavailable"
    else:
        try:
            action, amount, info = choose(state, model, hero, trials=80, corrections=("payout",),
                                          respect_legacy_time_limit=True, **kwargs)
        except DecisionBudgetExceeded:
            reason = "decision-deadline"
        else:
            if action == "raise" and not can_raise:
                action, amount, _ = max((row for row in info["options"] if row[0] != "raise"),
                                        key=lambda row: row[2])
            return (action, amount), info, None
    return conservative_action(state, hero), None, reason
