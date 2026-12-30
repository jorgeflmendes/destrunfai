#!/usr/bin/env python3
"""SUECA-P1 adapter for alxmra/relesu (BasicHeuristicAgent and optional DQNAgent)."""

import logging
import os
import sys

# Silence upstream game.log file creation before importing game.py
logging.basicConfig(handlers=[logging.NullHandler()], level=logging.CRITICAL)

UPSTREAM_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "upstream"))
sys.path.insert(0, UPSTREAM_DIR)

from cards import Card, Rank, Suit  # noqa: E402
from game import Sueca, null_card  # noqa: E402
from agents import BasicHeuristicAgent, DQNAgent  # noqa: E402

RANK_FROM_CHAR = {
    "2": Rank.TWO,
    "3": Rank.THREE,
    "4": Rank.FOUR,
    "5": Rank.FIVE,
    "6": Rank.SIX,
    "Q": Rank.QUEEN,
    "J": Rank.JACK,
    "K": Rank.KING,
    "7": Rank.SEVEN,
    "A": Rank.ACE,
}
RANK_TO_CHAR = {v: k for k, v in RANK_FROM_CHAR.items()}

SUIT_FROM_CHAR = {
    "C": Suit.CLUBS,
    "D": Suit.DIAMONDS,
    "H": Suit.HEARTS,
    "S": Suit.SPADES,
}
SUIT_TO_CHAR = {v: k for k, v in SUIT_FROM_CHAR.items()}


def parse_card(token: str) -> Card:
    return Card(RANK_FROM_CHAR[token[0].upper()], SUIT_FROM_CHAR[token[1].upper()], 1)


def format_card(card: Card) -> str:
    return f"{RANK_TO_CHAR[card.rank]}{SUIT_TO_CHAR[card.suit]}"


class BridgeSueca(Sueca):
    """Subclasses upstream Sueca so we can capture the agent's chosen card on GO
    and synchronize all 4 plays strictly from the arena's PLAY stream."""

    def __init__(self):
        super().__init__()
        self.captured_card = None
        self.capturing = False

    def play(self, plr, card):
        if self.capturing:
            self.captured_card = card
            return True
        return super().play(plr, card)

    def apply_external_play(self, seat: int, card: Card, my_seat: int):
        # For seats other than my_seat, place the observed card into their hand slot
        # right before calling super().play() so upstream Sueca.__submit_card works untouched.
        if seat != my_seat:
            self.distribution[seat] = [card] + [null_card()] * 9
        self.next_player = seat
        ok = super().play(seat, card)
        if not ok:
            # Force-sync table/trick state if upstream validation differs on placeholder hands
            self.distribution[seat] = [card] + [null_card()] * 9
            self.next_player = seat
            super().play(seat, card)


def main() -> int:
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "heuristic"
    checkpoint = sys.argv[2] if len(sys.argv) > 2 else None

    game = None
    agent = None
    my_seat = 0

    dqn_device = None
    if mode == "dqn":
        import torch
        dqn_device = torch.device("cpu")

    stdin = sys.stdin
    stdout = sys.stdout

    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0]

        if cmd == "HELLO":
            stdout.write(f"READY relesu:{mode}\n")
            stdout.flush()
        elif cmd == "NEW":
            # NEW <game_id> <seat> <trump_card> <trump_owner> <leader> <c0> ... <c9>
            my_seat = int(parts[2])
            trump_card = parse_card(parts[3])
            leader = int(parts[5])
            hand = [parse_card(tok) for tok in parts[6:]]

            game = BridgeSueca()
            game.trump = trump_card.suit
            game.first_player = leader
            game.next_player = leader
            game.distribution = [[null_card()] * 10 for _ in range(4)]
            game.distribution[my_seat] = list(hand)

            if mode == "heuristic":
                agent = BasicHeuristicAgent(game, my_seat)
            elif mode == "dqn":
                if agent is None:
                    agent = DQNAgent(game, my_seat, dqn_device)
                    if checkpoint:
                        agent.load(checkpoint)
                    agent.set_eps_start(0.0)
                    agent.set_eps_end(0.0)
                else:
                    agent.id = my_seat
                    agent.reset_game(game)
            else:
                sys.stderr.write(f"Unknown relesu mode: {mode}\n")
                return 1
        elif cmd == "PLAY":
            seat = int(parts[1])
            card = parse_card(parts[2])
            game.apply_external_play(seat, card, my_seat)
        elif cmd == "GO":
            game.next_player = my_seat
            game.captured_card = None
            game.capturing = True
            agent.make_play()
            game.capturing = False
            chosen = game.captured_card
            if chosen is None:
                # Fallback to first valid card if upstream agent skipped
                valid = game.get_valid_moves(my_seat, object=True)
                chosen = valid[0]
            stdout.write(f"MOVE {format_card(chosen)}\n")
            stdout.flush()
        elif cmd == "END":
            game = None
        elif cmd == "QUIT":
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
