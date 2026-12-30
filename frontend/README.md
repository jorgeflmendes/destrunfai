# Sueca Web

The simulator plays against native agents through the Rust bridge. The live advisor runs DestrunfAI Human in a Web Worker and uses the cards entered at the table.

## Local setup

From the repository root, with Python 3.11+ and stable Rust installed:

```sh
rustup target add wasm32-unknown-unknown
python3 frontend/server.py
```

Open <http://127.0.0.1:8765>. The server builds the native agents, web bridge and WebAssembly module on startup. Use `--no-build` to reuse the existing binaries or `--port 9000` to choose another port.

External agents appear after you run `./scripts/setup-agents.sh`. The server supports one local match at a time. Stop it with Ctrl+C.

## Simulator

Choose a partner and two opponents, then start a match. Play highlighted cards, and follow the trick history and team scores. The match ends when either team reaches four match points.

## Live advisor

Open the [hosted advisor](https://jorgeflmendes.github.io/destrunfai/) or select **Live hand advisor** on the local server.

1. Choose the exposed trump and its owner. Set **First to play** if someone other than the next player leads.
2. Select your ten cards. If you hold the exposed trump, select just the other nine.
3. Tap **Start hand**. Enter each player's card in turn. On your turn, tap the card you actually played, even if it differs from the recommendation.

Use **Undo last play** to correct an entry. If a later card shows that a player could have followed suit earlier, the advisor flags the player and trick. Check the recorded plays before treating it as a revoke.

## Possible cards

In either mode, tap **Left**, **Partner** or **Right** below the table to see
possible cards by suit. The preview shows up to three cards with at least a
50% chance of being held, or the remaining suits when none reach that threshold.
Gold marks a known card. Estimates give equal weight to all deals consistent
with your hand, the exposed trump and the plays so far.

## Simulator recordings

To save completed simulator hands locally, start the server with recording enabled.

```sh
python3 frontend/server.py --record-games agents/destrunfai/data/human_games.jsonl
```

The file contains card plays, agent IDs, search budget, and final scores. Recording is off by default. No player names are collected, and incomplete hands are discarded.

Convert recorded hands to training samples using the Human engine as the policy teacher:

```sh
python3 agents/destrunfai/train/replays.py --replays agents/destrunfai/data/human_games.jsonl --out agents/destrunfai/data/human_replays.bin
```

The converter reconstructs each deal and runs the Human engine to label moves. The recorded hands supply the ownership labels and the final scores supply the value targets. Reserve separate games for validation.

## Updating the web model

Run `python3 scripts/export_web.py` from the repository root after changing the
Human weights or search code. The local server serves the result from
`target/web/destrunfai-human.wasm`. To update another site, pass
`--out path/to/destrunfai-human.wasm` and serve the module beside
`advisor-worker.js`. The worker runs the Human search locally with a 200 ms
budget. Starting the local server without `--no-build` also rebuilds the module.

## GitHub Pages

Select **GitHub Actions** in the repository's Pages settings, then run **Publish live advisor**
from the Actions tab. The workflow builds the current Human weights into the static
advisor. The native simulator runs through the local server.

To preview the Pages build, run `python3 scripts/export_web.py --site`, then
`python3 -m http.server 8000 --bind 127.0.0.1 --directory target/pages`.
