<p align="center">
  <img src="agents/destrunfai/logo.png" alt="DestrunfAI" width="420">
</p>

<h1 align="center">DestrunfAI &amp; Sueca Arena</h1>

<p align="center">
  <strong>A Rust engine, WebAssembly advisor, and benchmark arena for Portuguese Sueca.</strong>
</p>

<p align="center">
  Neural-guided PUCT-ISMCTS, Bayesian hidden-hand inference, and exact Î±Î¼/PVS endgame search â€” ranked #1 Elo across 24 agents in 55,200 games.
</p>

<p align="center">
  <a href="https://github.com/jorgeflmendes/destrunfai/actions/workflows/ci.yml"><img src="https://github.com/jorgeflmendes/destrunfai/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-B45309" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/Rust-2021-20201D" alt="Rust 2021">
  <img src="https://img.shields.io/badge/WebAssembly-live%20advisor-20201D" alt="WebAssembly live advisor">
</p>

<p align="center">
  <a href="https://jorgeflmendes.github.io/destrunfai/">Open the live advisor</a>
</p>

<p align="center">
  <a href="#tournament-standings">Standings</a> Â·
  <a href="#quick-start">Quick start</a> Â·
  <a href="#engine">Engine</a> Â·
  <a href="#benchmarks">Benchmarks</a> Â·
  <a href="#sueca-arena">Sueca Arena</a> Â·
  <a href="#tests">Tests</a>
</p>

DestrunfAI is a Rust engine for Portuguese Sueca. Play against it in the [simulator](#web-interface), open the [live advisor](https://jorgeflmendes.github.io/destrunfai/) or run a [tournament](#benchmarks) with Sueca Arena.

## Tournament standings

**DestrunfAI Human finished first with 1309.7 Elo**, followed by DestrunfAI Default.
Each agent played 4,600 games against 23 opponents. The 95% confidence interval for the gap between the two models includes zero.

| Rank | Agent | Elo |
| ---: | --- | ---: |
| 1 | **DestrunfAI Human** | 1309.7 |
| 2 | **DestrunfAI Default** | 1307.7 |
| 3 | `mcts:ismcts` | 1263.6 |
| 4 | `mcts:ismcts-scores` | 1262.4 |
| 5 | `mcts:ismcts-fast` | 1255.6 |
| 6 | `mcts:ismcts-nast` | 1254.9 |
| 7 | `freesueca:mc` | 1252.7 |
| 8 | `kitsune:pimc` | 1252.1 |
| 9 | `mcts:duct` | 1246.6 |
| 10 | `gaips:hybrid` | 1233.2 |
| 11 | `gaips:rbo` | 1231.3 |
| 12 | `gaips:trick` | 1227.9 |
| 13 | `heuristic` | 1221.3 |
| 14 | `gaips:smart` | 1214.7 |
| 15 | `gaips:timelimited` | 1211.5 |
| 16 | `gse:cooperative` | 1151.7 |
| 17 | `gse:predictor` | 1149.5 |
| 18 | `gse:maxpoints` | 1148.7 |
| 19 | `suecann:pimc` | 1147.0 |
| 20 | `gse:maxrounds` | 1120.3 |
| 21 | `gaips:rule` | 1035.2 |
| 22 | `relesu:heuristic` | 1000.7 |
| 23 | `random` | 1000.0 |
| 24 | `gse:greedy` | 999.4 |

Ratings use match points across 55,200 games, with `random` fixed at 1000 Elo.
See the [head-to-head results and confidence intervals](results/full.md) and [agent credits](#agents).

## Quick start

Run the scripts from the repository root with a POSIX shell, stable Rust and a C linker.
Both scripts build the release binaries automatically.

```sh
# Choose your seat, partner and opponents
./scripts/play.sh

# Play alongside the heuristic against two copies of DestrunfAI Human
./scripts/play.sh --partner heuristic --opp destrunfai:human --target-mp 4

# Compare Default with the heuristic over 20 deals played from both sides
./scripts/match.sh --team0 destrunfai --team1 heuristic --games 20 --duplicate --threads 4 --time-ms 90
```

### Web interface

The local server requires Python 3.11 or newer and the Rust WebAssembly target.

```sh
rustup target add wasm32-unknown-unknown
python3 frontend/server.py
```

Open <http://127.0.0.1:8765> to play against agents or select **Live hand advisor** to record a game and get recommendations in the browser. The [frontend guide](frontend/README.md) covers recording and exporting the Human model.

## Engine

| Component | Method |
| --- | --- |
| Neural inference | SuecaNet residual MLP with a 416-feature input and policy, value, and card-ownership heads |
| Hidden-hand inference | Bayesian importance sampling with neural card-ownership predictions |
| Early-game search | Neural-guided PUCT-ISMCTS |
| Late-game search | Adaptive Î±Î¼ search over possible hidden hands |
| Double-dummy solver | Principal variation search with a Zobrist transposition table |
| Training | Multithreaded expert-iteration self-play and a PyTorch trainer with binary weight export |

Both agents load [bundled weights](agents/destrunfai/weights) directly in Rust.
`destrunfai` runs Default. The live advisor runs `destrunfai:human`, trained with a mix of partners and opponents. See the [training guide](docs/HUMAN.md) for the data and search settings.

## Benchmarks

The [round robin](results/full.md) covered all 276 pairings of 24 agents. Each team used the same agent in both seats.
Every pairing played the same 100 deals twice, rotating the hands one seat for the second game.
The [raw results](results/full.json) include the per-deal scores and model hashes.

To run the same field and seed, build the release binaries and install the external
agents with the [setup script](#agents). The command below uses four parallel games throughout to limit memory
use with Relesu. The published run used 25 for other matchups. Timed results vary
with CPU load. The scripts require Python 3.11+ and NumPy.

```sh
cargo build --release --locked -p sueca-arena -p destrunfai
agents=$(python3 -c 'import json; print(",".join(json.load(open("results/full.json"))["config"]["agents"]))')
python3 scripts/tournament.py --agents "$agents" --seed 82736421 --deals 100 --threads 4 --time-ms 200 --out-json target/full.json --out-md target/full.md
```

See the [evaluation protocol](docs/EVALUATION.md) for scoring, uncertainty and
comparisons with fixed partners.

## Sueca Arena

### Agents

The arena includes both DestrunfAI models, `heuristic`, `random` and interactive play as `human`. Use `--list` to check the registry.

```sh
./scripts/match.sh --list
```

| Family | Authors | Agent IDs | Runtime |
| --- | --- | --- | --- |
| Sueca Engine | [SimÃ£o Martins](https://github.com/KitsuneX7/Sueca-engine) | `kitsune:pimc` | Rust |
| SuecaNN | [Andre Cardoso](https://github.com/Mycsina/suecann) | `suecann:pimc` | Rust |
| FreeSueca | [David Lopes](https://github.com/dlopes0/freesueca) | `freesueca:mc` | C++20 |
| GAIPS | [Filipa Correia](https://github.com/GAIPS/sueca-solver) ([GAIPS, INESC-ID](https://gaips.inesc-id.pt), IST) | `gaips:rule`, `gaips:trick`, `gaips:smart`, `gaips:rbo`, `gaips:hybrid`, `gaips:timelimited` | C# / Mono |
| MCTS | [Pedro Fernandes](https://github.com/pedrorfernandes/mcts) ([FEUP](https://hdl.handle.net/10216/85713)) | `mcts:ismcts`, `mcts:ismcts-fast`, `mcts:ismcts-scores`, `mcts:ismcts-nast`, `mcts:duct` | Node.js |
| Game of Sueca Engine | [Frederico Silva, Pedro Mateus, Guilherme LeitÃ£o](https://github.com/GuilhermeLeitao2002/Game-of-Sueca-Engine) (IST) | `gse:greedy`, `gse:maxpoints`, `gse:maxrounds`, `gse:cooperative`, `gse:predictor` | Python |
| Relesu | [Miguel Neto](https://github.com/alxmra/relesu) | `relesu:heuristic` | Python |

The setup script checks out a pinned revision of each external project. It stops if an existing checkout points to a different commit. Both PIMC agents require stable Rust. FreeSueca
needs a C++20 compiler. GAIPS needs `mono-devel` (including System.Data.Linq and
System.ServiceModel), MCTS needs Node.js and npm, and the Python agents need
NumPy. Relesu also needs PyTorch.

```sh
./scripts/setup-agents.sh
```

See [agents/registry.toml](agents/registry.toml) for individual descriptions and timeouts.

### Match options

The arena sends the same move limits to both teams over [SUECA-P1](docs/PROTOCOL.md). Fixed policies may finish early.

| Option | Meaning |
| --- | --- |
| `--time-ms` | Wall-clock time per move in milliseconds |
| `--iters` | Search iterations, simulations, or evaluations per move |
| `--worlds` | Number of sampled hidden-hand assignments per move |
| `--depth` | Exact minimax lookahead in tricks (`0` disables it) |
| `--games` | Number of deals before rotation |
| `--threads` | Parallel games |
| `--seed` | Reproducible deal seed |
| `--duplicate` | Play each deal twice with rotated hands |

```sh
# Equal time budget
./scripts/match.sh --team0 destrunfai --team1 mcts:ismcts --games 40 --duplicate --threads 8 --time-ms 50

# Equal search budget without exact minimax
./scripts/match.sh --team0 destrunfai --team1 mcts:ismcts --games 40 --duplicate --threads 8 --iters 400 --worlds 20 --depth 0

# Independent agents at each seat
./scripts/match.sh --p0 destrunfai --p1 gaips:smart --p2 heuristic --p3 mcts:ismcts --games 10 --duplicate

# Two humans on the same team
./scripts/play.sh --p0 human --p1 gaips:smart --p2 human --p3 mcts:ismcts --target-mp 4
```

### Add an agent

1. Implement the native Rust `Agent` trait or the six-command [SUECA-P1 protocol](docs/PROTOCOL.md).
2. For an external agent, place its adapter under `agents/<agent-id>/` and register its command in [agents/registry.toml](agents/registry.toml).
3. Replace `my-agent` with the registered ID and run a smoke test.

   ```sh
   ./target/release/sueca-arena smoke my-agent --games 10
   ```

Ad-hoc external agents can also be run using `cmd:python3 my_bot.py` as the agent ID.

## Game rules

Four players sit in two partnerships, seats 0 and 2 against 1 and 3. Each player receives ten cards. The exposed trump counts as one of its owner's ten cards. The next player leads.

Players must follow suit when possible. The strongest trump wins the trick. If nobody plays a trump, the strongest card of the suit led wins. The winner leads the next trick.

| Card rank (strongest first) | A | 7 | K | J | Q | 6 | 5 | 4 | 3 | 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Card points | 11 | 10 | 4 | 3 | 2 | 0 | 0 | 0 | 0 | 0 |

A hand contains 120 card points. Match scoring awards 4 points for 120 card points (*bandeira*), 2 for 91â€“119 (*capote*), 1 for 61â€“90, and 0 for a 60â€“60 draw.

## Tests

```sh
cargo test --workspace --locked --release
python3 -m unittest discover -s scripts
node --test frontend/*.test.js
```

The tournament tests require NumPy. The frontend tests use Node's built-in test runner.

## License

The Rust packages are licensed under the [MIT License](LICENSE). Third-party agents retain their upstream licensing terms.
