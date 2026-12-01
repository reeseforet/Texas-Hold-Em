# APEX

A 6-max No-Limit Hold'em bot for the class server (`binaya07/ai-poker-server`).

**How it decides:** estimates each opponent's likely hands from per-player stats
(how often they play, raise and fold), computes equity with a vectorised NumPy
Monte Carlo (8,000 samples live, 5–70 ms per decision), then picks the action with
the highest expected value, with exploit adjustments (value-bet callers, steal from
folders) and caps on fold equity so it does not over-bet all-in.

**Tuned for the current server rules:** stacks carry over between hands, 1,000 start,
10/20 blinds, 100 hands, 5 s per decision.

## Run

```
pip install -r requirements.txt
python client.py YOUR_PLAYER_ID ws://SERVER_ADDRESS:8000/ws --name "APEX"
```

- `--final` — final-table mode (tighter preflop vs a table of strong bots).
- `--fresh` — ignore saved opponent notes (`apex_memory.json`).

The client reconnects by itself if the connection drops. See `RUN_ME.txt`.

## Files

- `client.py` — websocket client for the class server
- `bot.py` — decision logic
- `apex_core.py` — card encoding and NumPy equity engine
- `data/` — precomputed 5-card hand scores and preflop rankings
