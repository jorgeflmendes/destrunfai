#!/usr/bin/env python3
"""SUECA-P1 adapter for GuilhermeLeitao2002/Game-of-Sueca-Engine."""

import os
import random
import sys
import time
import types
from collections import Counter

# Provide a lightweight no-op termcolor stub so upstream Player/Game imports cleanly
# without extra pip dependencies (all output stays pure SUECA-P1 on stdout).
if "termcolor" not in sys.modules:
    tc = types.ModuleType("termcolor")
    tc.colored = lambda text, *args, **kwargs: str(text)
    sys.modules["termcolor"] = tc

UPSTREAM_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "upstream"))
sys.path.insert(0, UPSTREAM_DIR)

from Card import Card, RANKS, SUITS, SUIT_INDEX  # noqa: E402
from Game import Game, STRATEGIES  # noqa: E402
from Player import BeliefPlayer, PredictorPlayer  # noqa: E402
from Team import Team  # noqa: E402

SUIT_FROM_CHAR = {"C": "clubs", "D": "diamonds", "H": "hearts", "S": "spades"}
SUIT_TO_CHAR = {"clubs": "C", "diamonds": "D", "hearts": "H", "spades": "S"}


def parse_card(token: str) -> Card:
    rank = token[0].upper()
    suit = SUIT_FROM_CHAR[token[1].upper()]
    return Card(suit, rank)


def format_card(card: Card) -> str:
    return f"{card.rank}{SUIT_TO_CHAR[card.suit]}"


class MockGame:
    """Minimal game facade expected by upstream Game-of-Sueca-Engine strategies."""

    def __init__(self, trump_card: Card, seat: int, strategy_cls, leader: int):
        self.verbose = False
        self.mode = "auto"
        self.trump = trump_card
        self.current_round = 0

        team0 = Team("Team0")
        team1 = Team("Team1")
        self.teams = [team0, team1]

        # Upstream ids: 1,2 = Team0; 3,4 = Team1.
        # Map arena seats: seat 0 -> id 1 (Team0), seat 2 -> id 2 (Team0),
        #                  seat 1 -> id 3 (Team1), seat 3 -> id 4 (Team1).
        seat_to_id = {0: 1, 2: 2, 1: 3, 3: 4}
        seat_to_team = {0: team0, 2: team0, 1: team1, 3: team1}

        self.players_by_seat = {}
        for s in range(4):
            cls = strategy_cls if s == seat else STRATEGIES["random"]
            p = cls(seat_to_id[s], f"P{s}", seat_to_team[s], False)
            seat_to_team[s].add_player(p)
            self.players_by_seat[s] = p

        self.me = self.players_by_seat[seat]
        self.playersOrder = [self.players_by_seat[(leader + i) % 4] for i in range(4)]

    def evaluate_round(self, cards_played):
        return Game.evaluate_round(self, cards_played)

    def rotate_order_to_winner(self, winner_seat: int):
        self.playersOrder = [self.players_by_seat[(winner_seat + i) % 4] for i in range(4)]


def populate_fair_predictor_hands(game: MockGame, my_seat: int, played_cards: set[Card], trick_cards: list[Card], trump_card: Card, trump_owner: int):
    """Upstream PredictorPlayer inspects other players' `.hand` lists.
    To play fairly under imperfect information, sample one belief-consistent hidden hand
    distribution for the other 3 seats from the unseen cards."""
    my_hand = set(game.me.hand)
    unseen = [
        Card(s, r)
        for s in SUITS
        for r in RANKS
        if Card(s, r) not in played_cards and Card(s, r) not in my_hand
    ]
    # Compute expected remaining hand sizes for each other seat
    trick_seats = [
        next(s for s, p in game.players_by_seat.items() if p is game.playersOrder[i])
        for i in range(len(trick_cards))
    ]
    my_size = len(game.me.hand)
    target_sizes = {}
    for s in range(4):
        if s == my_seat:
            continue
        target_sizes[s] = my_size - (1 if s in trick_seats else 0)
        game.players_by_seat[s].hand = []

    # Place exposed trump card if still unseen and owned by another seat
    if trump_owner != my_seat and trump_card in unseen and target_sizes[trump_owner] > 0:
        game.players_by_seat[trump_owner].add_card(trump_card)
        unseen.remove(trump_card)
        target_sizes[trump_owner] -= 1

    random.shuffle(unseen)
    other_seats = [s for s in range(4) if s != my_seat]
    for card in unseen:
        # Prefer seats allowed by beliefs that still need cards
        s_idx = SUIT_INDEX[card.suit]
        allowed = [
            s for s in other_seats
            if target_sizes[s] > 0 and game.me.beliefs[game.players_by_seat[s].id - 1, s_idx, card.order] > 0
        ]
        if not allowed:
            allowed = [s for s in other_seats if target_sizes[s] > 0]
        if allowed:
            chosen = random.choice(allowed)
            game.players_by_seat[chosen].add_card(card)
            target_sizes[chosen] -= 1


def main() -> int:
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "cooperative"
    if mode not in STRATEGIES:
        sys.stderr.write(f"Unknown Game-of-Sueca-Engine strategy: {mode}\n")
        return 1

    strategy_cls = STRATEGIES[mode]
    game = None
    my_seat = 0
    trump_card = None
    trump_owner = 0
    trick_cards: list[Card] = []
    trick_seats: list[int] = []
    played_cards: set[Card] = set()
    round_suit = ""

    stdin = sys.stdin
    stdout = sys.stdout

    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0]

        if cmd == "HELLO":
            stdout.write(f"READY gse:{mode}\n")
            stdout.flush()
        elif cmd == "NEW":
            # NEW <game_id> <seat> <trump_card> <trump_owner> <leader> <c0> ... <c9>
            my_seat = int(parts[2])
            trump_card = parse_card(parts[3])
            trump_owner = int(parts[4])
            leader = int(parts[5])
            game = MockGame(trump_card, my_seat, strategy_cls, leader)
            trick_cards = []
            trick_seats = []
            played_cards = set()
            round_suit = ""
            for tok in parts[6:]:
                c = parse_card(tok)
                game.me.add_card(c)
                if isinstance(game.me, BeliefPlayer):
                    game.me.update_beliefs_initial(c)
        elif cmd == "PLAY":
            seat = int(parts[1])
            card = parse_card(parts[2])
            if not trick_cards:
                round_suit = card.suit
            trick_cards.append(card)
            trick_seats.append(seat)
            played_cards.add(card)
            if seat == my_seat:
                if card in game.me.hand:
                    game.me.hand.remove(card)
            else:
                if isinstance(game.me, BeliefPlayer):
                    game.me.update_beliefs(card, round_suit, game.players_by_seat[seat], "auto")
            if len(trick_cards) == 4:
                res = game.evaluate_round(trick_cards)
                winner_seat = trick_seats[res.winner]
                game.rotate_order_to_winner(winner_seat)
                game.current_round += 1
                trick_cards = []
                trick_seats = []
                round_suit = ""
        elif cmd == "GO":
            time_ms = int(parts[1]) if len(parts) > 1 else 0
            iters_cap = 0
            worlds_cap = 0
            for tok in parts[2:]:
                if tok.startswith("iters="):
                    iters_cap = int(tok[6:])
                elif tok.startswith("worlds="):
                    worlds_cap = int(tok[7:])

            pos = len(trick_cards)
            if isinstance(game.me, PredictorPlayer):
                target_w = worlds_cap if worlds_cap > 0 else (iters_cap if iters_cap > 0 else (32 if time_ms > 0 else 1))
                deadline = (time.perf_counter() + time_ms / 1000.0) if time_ms > 0 else float("inf")
                votes: Counter[str] = Counter()
                card_by_tok: dict[str, Card] = {}
                saved_my_hand = list(game.me.hand)
                for w_idx in range(max(1, target_w)):
                    if w_idx >= 1 and time.perf_counter() >= deadline:
                        break
                    game.me.hand = list(saved_my_hand)
                    populate_fair_predictor_hands(game, my_seat, played_cards, trick_cards, trump_card, trump_owner)
                    pick = game.me.choose_card(pos, round_suit, list(trick_cards), game)
                    game.me.hand = list(saved_my_hand)
                    tok_c = format_card(pick)
                    votes[tok_c] += 1
                    card_by_tok[tok_c] = pick
                chosen = card_by_tok[votes.most_common(1)[0][0]]
            else:
                chosen = game.me.choose_card(pos, round_suit, trick_cards, game)
            stdout.write(f"MOVE {format_card(chosen)}\n")
            stdout.flush()
        elif cmd == "END":
            game = None
        elif cmd == "QUIT":
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
