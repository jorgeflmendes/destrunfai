# DestrunfAI Human

The live advisor uses `destrunfai:human`. It starts from the Default model and trains against a mix of playing styles. The original training set contained 4,000 simulated games (92,125 decisions). A separate seed produced 400 validation games (9,204 decisions). Neither set contained games played by people.

## Search

Human tracks each other player's behaviour separately. It reserves 20% of its regular samples for deals that satisfy the card history without applying behavioural assumptions. With automatic search settings and at least 150 ms per move, it waits until four tricks remain before starting exact root search.

## Training

In each block of 20 games, the generator plays ten self-play games, five against external partnerships, three with mixed partners and two against synthetic playing styles. Mixed games use the bundled [Human weights](../agents/destrunfai/weights/destrunfai_human.szw), so a new run will differ from the original training run.

Install NumPy and PyTorch and [set up the external agents](../README.md#agents). The generator uses MCTS, GAIPS and Game of Sueca Engine. Run these commands from the repository root.

```sh
cargo build --release -p destrunfai
mkdir -p agents/destrunfai/data
./target/release/destrunfai-human datagen agents/destrunfai/data/human_train.bin 4000 16 421001 agents/destrunfai/weights/destrunfai_default.szw
./target/release/destrunfai-human datagen agents/destrunfai/data/human_val.bin 400 12 421002 agents/destrunfai/weights/destrunfai_default.szw
python3 agents/destrunfai/train/train.py \
    --data agents/destrunfai/data/human_train.bin \
    --validation-data agents/destrunfai/data/human_val.bin \
    --init-pt agents/destrunfai/train/destrunfai_default.pt \
    --save-pt agents/destrunfai/train/destrunfai_human_next.pt \
    --out agents/destrunfai/weights/destrunfai_human_next.szw \
    --epochs 8 --batch-size 1024 --lr 0.00015 --seed 421003 --distill-weight 0.15
```

The [web frontend](../frontend/README.md) can record completed simulator hands for training.
Use the [evaluation protocol](EVALUATION.md) to compare checkpoints on separate deals.
