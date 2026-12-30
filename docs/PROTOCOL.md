# SUECA-P1 agent protocol

The arena keeps each agent process alive across deals. Read one line at a time from stdin and flush each reply to stdout. Write diagnostics to stderr. Only `HELLO` and `GO` expect replies.

## Cards and seats

A card is a rank followed by a suit, such as `AS` (ace of spades) or `7H` (seven of hearts).
Ranks from weakest to strongest are `2 3 4 5 6 Q J K 7 A`. Suits are `C` (clubs), `D` (diamonds), `H` (hearts) and `S` (spades).

Play proceeds from seat 0 to 1, 2, 3 and back to 0. Team 0 occupies seats 0 and 2. Team 1 occupies seats 1 and 3.

## Example

Seat 0 leads the first trick. The exposed trump is the seven of hearts, held by seat 3.
The prefixes identify the sender and are omitted on the wire.

```text
Arena   HELLO 1
Agent   READY example
Arena   NEW 42 0 7H 3 0 2C QC AC 3D 6D KD 4H JH 5S AS
Arena   GO 200
Agent   MOVE AC
Arena   PLAY 0 AC
Arena   PLAY 1 3C
Arena   PLAY 2 7C
Arena   PLAY 3 KC
```

Update the hand on `PLAY`. The arena sends it to every seat, including the agent that just replied with `MOVE`. Removing a card on both messages would process the same play twice.

## Commands

| Arena sends | Agent replies | When |
| --- | --- | --- |
| `HELLO 1` | `READY <name>` | Once per process |
| `NEW <game_id> <seat> <trump_card> <trump_owner> <first_leader> <c0> ... <c9>` | | Start of each deal |
| `PLAY <seat> <card>` | | After each play |
| `GO <time_ms> [iters=<N>] [worlds=<W>] [depth=<D>]` | `MOVE <card>` | On the agent's turn |
| `END <team0_card_pts> <team1_card_pts> <team0_match_pts> <team1_match_pts>` | | After the tenth trick |
| `QUIT` | | Exit with status 0 |

Reset deal state on `NEW`. The last ten fields are the agent's hand, including the exposed trump if the agent owns it. The arena can buffer `NEW` and `PLAY` until the next request or the end of the deal.

## Search limits

`time_ms` is the wall-clock budget for one move. Zero leaves timing to the agent.
Optional limits apply together. Stop when the first active limit is reached.

| Field | Limit |
| --- | --- |
| `iters` | Simulations, rollouts or evaluations |
| `worlds` | Sampled assignments of unseen cards |
| `depth` | Exact search depth in tricks, up to four plays per trick. Zero disables exact search. |
