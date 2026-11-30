# Texas-Hold-Em

A No-Limit Texas Hold’em bot built for the CSC 4444 AI competition. It reads public game state and its own cards over WebSocket, estimates the chip value of legal moves, and sends actions to the Bayou Poker server.

## Competition bot

**Corrected Learned V1** is the competition default. It loads the frozen logistic regression model from `baselines/learned_v1/model.json`. The model estimates opponent action likelihoods, which update the Bayesian hand ranges. Weighted Monte Carlo requests 80 trials. The one-step chip EV evaluator uses the existing fold assumptions and legal bet sizes to select a move.

Corrected payout accounting caps short calls at the remaining stack and uses whole-hand contributions for side-pot eligibility, folded chips, uncalled refunds, split pots, and odd chips. The bot validates the ledger against the public pot and street bet. A postflop reconnect can leave the ledger unavailable. In that case the bot checks when free or folds when facing a bet until it has a reconciled ledger. This fallback can give up a profitable call.

### Dependencies

- Use Python 3.11+ on macOS or Linux. From this repository, run `python3 -m pip install -r requirements.txt` to install the live client's `websockets` dependency. The trained model is included in the checkout.
- For a local game, keep the [Bayou Poker Server](https://github.com/binaya07/ai-poker-server) checkout beside this repository as `ai-poker-server`. Install its dependencies with `python3 -m pip install -r requirements.txt` from the server directory.

### Run locally or connect to the competition server

1. For a local game, start the server from `ai-poker-server` with `python3 -m uvicorn app.server:app --host 127.0.0.1 --port 8000`.
2. From this repository, start the competition bot with `python3 -u bot.py`. The startup log should show `Policy: corrected-v1` and model SHA-256 `61503a04e4ef47c4521406357d54c0e66b3a47f01e3a8e7a8bbfbdb3cb5b9b55`. A previously exported `POKER_EXPERIMENT` selects that policy. Run `unset POKER_EXPERIMENT` to restore the default in that shell.
3. For a remote competition server, set `POKER_URL` to the organizer’s WebSocket endpoint and run the same bot command. For a local six-seat game, run `python3 -u scripts/demo_bots.py --count 5` from `ai-poker-server`, then click **Start** in the browser once all six seats appear.

### Roll back to original Learned V1

Stop the current bot before starting another copy. Both policies use the same player ID and local process lock.

```sh
POKER_EXPERIMENT=original-v1 python3 -u bot.py
```

## Runtime map

| Area | Files |
|---|---|
| Live client, card parsing, and hand ranking | `bot.py` |
| Frozen prediction model and opponent ranges | `live_model.py`, `opponent_model.py`, `baselines/learned_v1/model.json` |
| Weighted simulation, EV, and payouts | `ev.py`, `v1_payout.py` |
| Live diagnostics and original-policy fallback | `betting_test.py`, `strategy.json` |

The research workspace documents evaluation, experiments, and test setup in `docs/experiments.md`.
