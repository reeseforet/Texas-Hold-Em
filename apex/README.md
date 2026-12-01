# APEX client

See the [branch README](../README.md) for setup, server connection, policy selection, and validation.

- `client.py` handles WebSocket messages and builds observations from server snapshots.
- `bot.py` selects actions with APEX's ranges, simulations, and expected-value scoring.
- `apex_core.py` contains the NumPy hand evaluator and simulation sampler.
- `payouts.py` reconstructs contributions and scores the optional side-pot policy.
- `data/` contains the hand ranking and preflop tables used by the client.
