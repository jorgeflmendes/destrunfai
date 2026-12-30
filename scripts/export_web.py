"""Build the browser agent with the current DestrunfAI Human weights."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target"
WASM_TARGET = "wasm32-unknown-unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--out", type=Path, help="Output module path")
    destination.add_argument("--site", action="store_true", help="Build the static advisor in target/pages")
    args = parser.parse_args()
    directory = TARGET / ("pages" if args.site else "web")
    output = (args.out or directory / "destrunfai-human.wasm").resolve()
    subprocess.run(["cargo", "build", "--locked", "--release", "--lib", "-p", "destrunfai",
                    "--target", WASM_TARGET, "--target-dir", TARGET], cwd=ROOT, check=True)
    artifact = TARGET / WASM_TARGET / "release/destrunfai.wasm"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        name = tmp.name
    try:
        shutil.copyfile(artifact, name)
        os.replace(name, output)
    finally:
        Path(name).unlink(missing_ok=True)
    if args.site:
        static = ROOT / "frontend/static"
        for filename in ("style.css", "game.js", "possibilities.js", "advisor.js", "advisor-worker.js"):
            shutil.copyfile(static / filename, directory / filename)
        shutil.copyfile(ROOT / "agents/destrunfai/logo.png", directory / "logo.png")
        html = (static / "index.html").read_text(encoding="utf-8")
        (directory / "index.html").write_text(html.replace("<body>", "<body data-static-advisor>"), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
