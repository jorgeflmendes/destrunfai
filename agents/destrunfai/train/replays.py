"""Convert completed web matches into expert-labelled training samples."""

import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "agents/destrunfai/weights/destrunfai_human.szw")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    records = []
    seen = set()
    for path in args.replays:
        for line in path.read_text(encoding="utf-8").splitlines():
            hand = json.loads(line)
            hand_id = (hand["game_id"], hand["hand"])
            if hand_id in seen:
                continue
            seen.add(hand_id)
            plays = [play for trick in hand["tricks"] for play in trick["cards"]]
            if len(plays) != 40:
                raise ValueError(f"Incomplete hand: {hand_id}")
            header = [hand["trump"], hand["trump_owner"], plays[0][0]]
            records.append(" ".join(str(value) for value in header + [value for play in plays for value in play]))
    if not records:
        parser.error("No completed hands")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ROOT / "target/release/destrunfai-human"), "replay-datagen",
                    str(args.out.resolve()), str(args.weights.resolve())],
                   input="\n".join(records) + "\n", text=True, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
