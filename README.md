# Combined poker bot

This branch uses the APEX strategy with an official-server legality check for short all-in raises. It also includes an experimental postflop scorer that uses Corrected Learned V1's contribution ledger and payout rules. The APEX hand ranking table and preflop data ship in `apex/data/`.

## Connect to a server

Install the client dependencies with Python 3.10 or newer:

```sh
python3 -m pip install -r apex/requirements.txt
```

Run from the repository root. Substitute the player ID assigned to your team and the organizer's WebSocket URL:

```sh
python3 -u apex/client.py YOUR_PLAYER_ID ws://SERVER_ADDRESS:8000/ws --name "APEX"
```

Use one client per player ID. The client reconnects with the same ID and saves opponent counts in `apex/apex_memory.json`. Add `--fresh` to start without loading saved counts. The default strategy requests 8,000 draws for its base postflop estimate.

To test the payout candidate on a separate seat or in a separate game, add `--policy side-pots`. The default is `--policy apex`.

## Run a local game

In the [Bayou Poker Server checkout](https://github.com/binaya07/ai-poker-server), install its requirements and start the server:

```sh
python3 -m pip install -r requirements.txt
python3 -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

From this branch's checkout, start the bot:

```sh
python3 -u apex/client.py YOUR_PLAYER_ID ws://127.0.0.1:8000/ws --fresh
```

Open [the local table](http://127.0.0.1:8000/) and start a hand after opponents join. To add five demo players, run `python3 scripts/demo_bots.py --count 5` from the server checkout.

## Policy and validation

APEX chooses preflop actions using position, ranges, and effective stacks. Its postflop strategy uses opponent-specific tendencies and weighted NumPy simulations. The optional scorer uses public stack snapshots to reconstruct whole-hand contributions. It considers side-pot eligibility, caps new contributions by each player's stack, refunds uncalled bets, and splits tied awards in server seat order. It uses APEX scoring when the ledger is unavailable or the extra scoring budget expires. The pot settlement for each projected response is exact. The responses, ranges, and future streets remain estimates.

The scorer averaged 138 fewer chips per match than APEX across 120 paired blocks (95% confidence interval of −368 to +91). Both modes had zero rejected actions and zero decisions above one second in that offline benchmark. APEX is the default based on the full comparison.

Run the payout and legality tests with pytest installed and the server checkout available:

```sh
POKER_SERVER_DIR=/path/to/ai-poker-server python3 -m pytest -q tests
```
