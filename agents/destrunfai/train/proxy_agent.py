"""Public-information policies for mixed-team Sueca benchmarks."""

import random
import sys

RANKS = "23456QJK7A"
SUITS = "CDHS"
POINTS = dict(zip(RANKS, (0, 0, 0, 0, 0, 2, 3, 4, 10, 11)))


def rank(card):
    return RANKS.index(card[0])


def key(card):
    return SUITS.index(card[1]), rank(card)


def strength(card, led, trump):
    return (2 if card[1] == trump else 1 if card[1] == led else 0, rank(card))


def patient(hand, trick, played, seat, trump):
    def discard(card):
        return card[1] == trump, POINTS[card[0]], rank(card)

    def boss(card):
        return all(r + card[1] in played or r + card[1] in hand for r in RANKS[rank(card) + 1:])

    if not trick:
        trumps = [c for c in hand if c[1] == trump]
        if len(trumps) >= 5 and boss(max(trumps, key=rank)):
            return max(trumps, key=rank)
        cash = [c for c in hand if c[1] != trump and boss(c) and POINTS[c[0]] >= 10]
        if cash:
            return max(cash, key=lambda c: POINTS[c[0]])
        return min(hand, key=lambda c: (c[1] == trump, POINTS[c[0]], sum(x[1] == c[1] for x in hand), rank(c)))

    led = trick[0][1][1]
    legal = [c for c in hand if c[1] == led] or hand
    winning_seat, winning = max(trick, key=lambda play: strength(play[1], led, trump))
    points = sum(POINTS[c[0]] for _, c in trick)
    last = len(trick) == 3
    if winning_seat % 2 == seat % 2:
        if last or (winning[1] == trump and winning[0] in "A7"):
            feed = [c for c in legal if c[1] != trump or led == trump]
            if feed:
                return max(feed, key=lambda c: POINTS[c[0]])
    else:
        winners = [c for c in legal if strength(c, led, trump) > strength(winning, led, trump)]
        if winners and (last or points >= 8 or any(boss(c) for c in winners)):
            return min(winners, key=discard)
    return min(legal, key=discard)


def aggressive(hand, trick, played, seat, trump):
    if not trick:
        trumps = [card for card in hand if card[1] == trump]
        if len(trumps) >= 3:
            return max(trumps, key=rank)
        return max(hand, key=lambda card: (POINTS[card[0]], rank(card)))
    led = trick[0][1][1]
    legal = [card for card in hand if card[1] == led] or hand
    winning_seat, winner = max(trick, key=lambda play: strength(play[1], led, trump))
    if winning_seat % 2 != seat % 2:
        winners = [card for card in legal if strength(card, led, trump) > strength(winner, led, trump)]
        if winners:
            return max(winners, key=lambda card: (POINTS[card[0]], rank(card)))
    return patient(hand, trick, played, seat, trump)


def main():
    style = sys.argv[1]
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        match parts[0]:
            case "HELLO":
                print(f"READY human-proxy:{style}", flush=True)
            case "NEW":
                seat = int(parts[2])
                trump = parts[3][1]
                hand = parts[6:]
                trick = []
                played = set()
                rng = random.Random("".join(sorted(hand)))
            case "PLAY":
                player, card = int(parts[1]), parts[2]
                if player == seat:
                    hand.remove(card)
                played.add(card)
                trick.append((player, card))
                if len(trick) == 4:
                    trick.clear()
            case "GO":
                if style == "lowest":
                    legal = [c for c in hand if not trick or c[1] == trick[0][1][1]] or hand
                    card = min(legal, key=key)
                elif style == "aggressive":
                    card = aggressive(hand, trick, played, seat, trump)
                elif style == "noisy" and rng.random() < 0.3:
                    legal = [c for c in hand if not trick or c[1] == trick[0][1][1]] or hand
                    card = rng.choice(legal)
                else:
                    card = patient(hand, trick, played, seat, trump)
                print(f"MOVE {card}", flush=True)
            case "QUIT":
                break


if __name__ == "__main__":
    main()
