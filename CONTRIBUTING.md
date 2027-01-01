# Contributing to DestrunfAI & Sueca Arena

Bug reports, new Sueca Arena agent adapters, benchmark improvements, and focused code changes are welcome.

## Development Setup

- Stable Rust toolchain with the `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`)
- Python 3.11+ with NumPy (for tournament and export scripts)
- Node.js (for frontend unit tests and syntax checks)

## Local Checks

Run the same checks executed by CI before opening a pull request:

```sh
cargo +stable fmt --all -- --check
cargo +stable test --workspace --locked --release
cargo +stable check --manifest-path frontend/bridge/Cargo.toml --locked
python3 -m unittest discover -s scripts
python3 scripts/export_web.py
node --test frontend/*.test.js
```

## Adding a Sueca Arena Agent

1. Implement the native Rust `Agent` trait or the six-command [SUECA-P1 protocol](docs/PROTOCOL.md).
2. Place external adapters under `agents/<agent-id>/` and register the command in [agents/registry.toml](agents/registry.toml).
3. Verify the adapter with `./target/release/sueca-arena smoke <agent-id> --games 10`.

## Guidelines

- Keep pull requests focused on a single logical change.
- Preserve deterministic seeded reproduction and duplicate-deal fairness in tournament benchmarks (see [docs/EVALUATION.md](docs/EVALUATION.md)).
- Respect upstream licenses for any third-party agent adapters.
