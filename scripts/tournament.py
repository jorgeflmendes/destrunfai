"""Duplicate-deal evaluation for the Sueca arena."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARENA = ROOT / "target/release/sueca-arena"
DEFAULT = "destrunfai"
HUMAN = "destrunfai:human"
RESAMPLES = 5000
CREDITS = {
    "freesueca": "[David Lopes](https://github.com/dlopes0/freesueca)",
    "kitsune": "[Simão Martins](https://github.com/KitsuneX7/Sueca-engine)",
    "suecann": "[Andre Cardoso](https://github.com/Mycsina/suecann)",
    "mcts": "[Pedro Fernandes](https://github.com/pedrorfernandes/mcts) ([FEUP](https://hdl.handle.net/10216/85713))",
    "gaips": "[Filipa Correia](https://github.com/GAIPS/sueca-solver) ([GAIPS, INESC-ID](https://gaips.inesc-id.pt), IST)",
    "gse": "[Frederico Silva, Pedro Mateus, Guilherme Leitão](https://github.com/GuilhermeLeitao2002/Game-of-Sueca-Engine) (IST)",
    "relesu": "[Miguel Neto](https://github.com/alxmra/relesu)",
}


def add_match_options(parser):
    parser.add_argument("--deals", type=int, default=100)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--time-ms", type=int, default=200)


def match_config(parser, args):
    if args.deals < 8 or args.threads < 1 or args.time_ms < 1 or not 0 <= args.seed < 2**64:
        parser.error("Use at least eight deals, positive threads and time, and an unsigned 64-bit seed.")
    return dict(deals=args.deals, seed=args.seed, threads=args.threads, time_ms=args.time_ms)


def fingerprints(agents):
    files = [ARENA, ROOT / "agents/registry.toml"]
    if "freesueca:mc" in agents:
        files.append(ROOT / "agents/freesueca/bin/freesueca")
    if {"kitsune:pimc", "suecann:pimc"}.intersection(agents):
        files.append(ARENA.with_name("sueca-pimc"))
    for agent, executable, model in ((DEFAULT, "destrunfai", "default"), (HUMAN, "destrunfai-human", "human")):
        if agent in agents:
            files.extend([ARENA.with_name(executable),
                          ROOT / f"agents/destrunfai/weights/destrunfai_{model}.szw"])
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def run(seats, config):
    deals = config["deals"]
    cmd = [ARENA, "match", "--duplicate", "--json", "--games", str(deals),
           "--seed", str(config["seed"]), "--threads", str(config["threads"]),
           "--time-ms", str(config["time_ms"])]
    for i, agent in enumerate(seats):
        cmd.extend([f"--p{i}", agent])
    print(" / ".join(seats), flush=True)
    result = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True)
    data = json.loads(result.stdout)
    data["threads"] = config["threads"]
    validate_match(data, seats, config)
    return data


def validate_match(data, seats, config):
    deals = config["deals"]
    points = np.asarray(data["pair_match_points"])
    if (data["seats"] != list(seats) or data["seed"] != config["seed"] or not data["duplicate"]
            or data["time_ms"] != config["time_ms"] or data["games"] != deals * 2
            or points.shape != (deals, 2) or points.sum(axis=0).tolist() != data["match_points"]
            or (points[:, 0] - points[:, 1]).tolist() != data["pair_mp_diffs"]
            or len(data["pair_card_diffs"]) != deals
            or sum(data["pair_card_diffs"]) != data["card_points"][0] - data["card_points"][1]
            or sum(data["card_points"]) != deals * 240
            or sum(data["wins"]) + data["draws"] != deals * 2):
        raise ValueError(f"Inconsistent arena output for {seats}")


def extend_schedule(config, previous):
    old = previous["config"]
    if any(old[key] != config[key] for key in ("seed", "deals", "time_ms", "anchor")):
        raise ValueError("The seed, deal count, time budget and anchor must match the original run.")
    agents = config["agents"]
    if agents[:len(old["agents"])] != old["agents"]:
        raise ValueError("Append new agents after the original field.")
    expected = set(itertools.combinations(old["agents"], 2))
    for match in previous["matches"]:
        pair = tuple(match["seats"][:2])
        if pair not in expected:
            raise ValueError(f"Unexpected or duplicate pairing: {pair}")
        validate_match(match, pair * 2, config)
        expected.remove(pair)
    if expected:
        raise ValueError("The original round robin is incomplete.")
    return [(a, b) for a, b in itertools.combinations(agents, 2) if b not in old["agents"]]


def prepare(config, previous=None):
    agents = config["agents"]
    hashes = fingerprints(agents)
    data = {"config": config, "sha256": hashes, "matches": []}
    if previous is None:
        schedule = list(itertools.combinations(agents, 2))
    else:
        schedule = extend_schedule(config, previous)
        for path, digest in hashes.items():
            if path.endswith(".szw") and path in previous["sha256"] and previous["sha256"][path] != digest:
                raise ValueError(f"Model changed since the original run: {path}")
        data["matches"].extend(previous["matches"])
        data["previous_runs"] = [*previous.get("previous_runs", []), {
            "config": previous["config"], "sha256": previous["sha256"],
            "match_count": len(previous["matches"]),
        }]
    np.random.default_rng(config["seed"]).shuffle(schedule)
    return data, schedule


def collect(config, previous=None):
    data, schedule = prepare(config, previous)
    for a, b in schedule:
        data["matches"].append(run([a, b, a, b], config))
    if fingerprints(config["agents"]) != data["sha256"]:
        raise RuntimeError("The engine or weights changed during evaluation.")
    return data


def bootstrap_counts(deals, seed):
    # Dealer rotates every four deals. Preserve each seat's sample size.
    rng = np.random.default_rng(seed)
    counts = np.empty((RESAMPLES, deals), dtype=np.int32)
    for dealer in range(4):
        size = len(range(dealer, deals, 4))
        counts[:, dealer::4] = rng.multinomial(size, np.full(size, 1 / size), size=RESAMPLES)
    return counts


def ratings(points, anchor):
    """Fit one Bradley-Terry model per sample, with half a point per side per matchup."""
    wins = points.astype(float) + 0.5
    i = np.arange(wins.shape[1])
    wins[:, i, i] = 0
    totals = wins + wins.transpose(0, 2, 1)
    scores = wins.sum(axis=2)
    strength = np.ones_like(scores)
    for _ in range(2000):
        expected = (totals / (strength[:, :, None] + strength[:, None, :])).sum(axis=2)
        updated = scores / expected
        updated /= updated[:, [anchor]]
        if np.max(np.abs(np.log(updated / strength))) < 1e-9:
            return 1000 + 400 * np.log10(updated)
        strength = updated
    raise ArithmeticError("Bradley-Terry fit did not converge")


def estimate(values):
    lo, hi = np.percentile(values[1:], [2.5, 97.5])
    return {"estimate": float(values[0]), "ci95": [float(lo), float(hi)]}


def analyze(data):
    config = data["config"]
    agents = config["agents"]
    deals = config["deals"]
    # Row zero is the observed tournament. Every matchup uses the same resampled deal indices.
    counts = np.vstack((np.ones(deals), bootstrap_counts(deals, config["seed"])))
    points = np.zeros((len(counts), len(agents), len(agents)))
    comparisons = []
    for match in data["matches"]:
        a, b = match["seats"][:2]
        i, j = agents.index(a), agents.index(b)
        pair_points = np.asarray(match["pair_match_points"])
        points[:, i, j], points[:, j, i] = (counts @ pair_points).T
        comparisons.append({
            "teams": [a, b],
            "match_margin": estimate((points[:, i, j] - points[:, j, i]) / (2 * deals)),
            "card_margin": estimate(counts @ match["pair_card_diffs"] / (2 * deals)),
        })
    elo = ratings(points, agents.index(config["anchor"]))
    for comparison in comparisons:
        i, j = map(agents.index, comparison["teams"])
        comparison["elo_difference"] = estimate(elo[:, i] - elo[:, j])
    return {"ratings": {a: estimate(elo[:, i]) for i, a in enumerate(agents)},
            "comparisons": comparisons, "resamples": RESAMPLES}


def interval(stat, digits=1):
    lo, hi = stat["ci95"]
    return f"{stat['estimate']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def report(data, title):
    config = data["config"]
    analysis = data["analysis"]
    threads = sorted({m.get("threads", config["threads"]) for m in data["matches"]})
    parallelism = " or ".join(map(str, threads))
    lines = [f"# {title}", "",
             f"{config['deals']} duplicate deals per matchup, {sum(m['games'] for m in data['matches']):,} games. "
             f"Seed {config['seed']}, {config['time_ms']} ms requested per move, {parallelism} threads.", "",
             "Ratings use match points. Brackets give pointwise 95% intervals from "
             f"{analysis['resamples']:,} paired bootstrap samples.", "",
             "| Agent | Authors | Elo |", "| --- | --- | ---: |"]
    for name, stat in sorted(analysis["ratings"].items(), key=lambda item: -item[1]["estimate"]):
        value = "1000 (fixed)" if name == config["anchor"] else interval(stat)
        authors = CREDITS.get(name.partition(":")[0], "")
        lines.append(f"| `{name}` | {authors} | {value} |")
    for comparison in analysis["comparisons"]:
        if set(comparison["teams"]) == {DEFAULT, HUMAN}:
            margin = comparison["match_margin"]
            if comparison["teams"][0] == DEFAULT:
                lo, hi = margin["ci95"]
                margin = {"estimate": -margin["estimate"], "ci95": [-hi, -lo]}
            lines.extend(["", f"Direct match, Human minus Default: {interval(margin, 3)} match points per game."])

    lines.extend(["", "Margins are per game, A minus B. Elo differences use the full field.", "",
                  "| A | B | W/D/L | Match points | Match margin | Card margin | Elo difference |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for match, comparison in zip(data["matches"], analysis["comparisons"]):
        a, b = comparison["teams"]
        wins, losses = match["wins"]
        left, right = match["match_points"]
        lines.append(f"| `{a}` | `{b}` | {wins}/{match['draws']}/{losses} | {left}–{right} | "
                     f"{interval(comparison['match_margin'], 3)} | {interval(comparison['card_margin'], 2)} | "
                     f"{interval(comparison['elo_difference'])} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", help="Comma-separated agents to run or append")
    parser.add_argument("--extend", type=Path, help="Reuse a complete tournament JSON")
    add_match_options(parser)
    parser.add_argument("--anchor", default="random")
    parser.add_argument("--title", default="Sueca Arena tournament")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()
    previous = None
    if args.extend:
        if not args.agents:
            parser.error("Specify the new agents with --agents.")
        previous = json.loads(args.extend.read_text(encoding="utf-8"))
    agents = [name.strip() for name in (args.agents or f"{DEFAULT},{HUMAN},heuristic,random").split(",")]
    if previous:
        agents = previous["config"]["agents"] + agents
    if len(set(agents)) != len(agents) or len(agents) < 2 or not all(agents) or args.anchor not in agents:
        parser.error("Choose distinct agents including the anchor.")
    if args.out_json.resolve() == args.out_md.resolve() or args.out_json.exists() or args.out_md.exists():
        parser.error("Choose two new output paths.")
    config = match_config(parser, args)
    config.update(agents=agents, anchor=args.anchor)
    data = collect(config, previous)
    data["analysis"] = analyze(data)
    markdown = report(data, args.title)
    for path in (args.out_json, args.out_md):
        path.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
    with args.out_md.open("x", encoding="utf-8") as file:
        file.write(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
