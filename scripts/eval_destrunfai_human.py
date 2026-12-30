"""Compare Default and Human with fixed partners and opponents."""

import argparse
import json
from pathlib import Path

import numpy as np

from tournament import (DEFAULT, HUMAN, RESAMPLES, add_match_options, bootstrap_counts,
                        estimate, fingerprints, interval, match_config, run)

CASES = {
    "heuristic": (None, "heuristic", None, "heuristic"),
    "ismcts": (None, "mcts:ismcts", None, "mcts:ismcts"),
    "gaips-smart": (None, "gaips:smart", None, "gaips:smart"),
    "gaips-rbo": (None, "gaips:rbo", None, "gaips:rbo"),
    "lowest-opponent": (None, "human-proxy:lowest", None, "heuristic"),
    "patient-opponent": (None, "human-proxy:patient", None, "heuristic"),
    "aggressive-opponent": (None, "human-proxy:aggressive", None, "heuristic"),
    "noisy-opponent": (None, "human-proxy:noisy", None, "heuristic"),
    "patient-partner": (None, DEFAULT, "human-proxy:patient", DEFAULT),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_match_options(parser)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or len(set(args.cases)) != len(args.cases):
        parser.error("Choose a new output file and distinct cases.")
    config = match_config(parser, args)
    engines = [DEFAULT, HUMAN]
    hashes = fingerprints(engines)
    counts = bootstrap_counts(args.deals, args.seed)
    comparisons = {}
    rng = np.random.default_rng(args.seed)
    for name in args.cases:
        rng.shuffle(engines)
        matches = {}
        for engine in engines:
            seats = [agent or engine for agent in CASES[name]]
            matches[engine] = run(seats, config)
        differences = {}
        for key in ("pair_mp_diffs", "pair_card_diffs"):
            delta = np.subtract(matches[HUMAN][key], matches[DEFAULT][key]) / 2
            differences[key] = estimate(np.r_[delta.mean(), counts @ delta / args.deals])
        comparisons[name] = {"matches": matches, "human_minus_default": differences}
        print(name, "match margin change", interval(differences["pair_mp_diffs"], 3))
    if fingerprints(engines) != hashes:
        raise RuntimeError("The engine or weights changed during evaluation.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump({"config": config, "sha256": hashes, "resamples": RESAMPLES,
                   "comparisons": comparisons}, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
