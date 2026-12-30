# Evaluation protocol

Build the release binaries and run the [tournament command](../README.md#benchmarks).
Choose the field, deal count, seed, thread count and search budget before starting.
Use a fresh seed for a held-out evaluation after tuning. Keep each run separate.

## Duplicate deals

Every matchup uses the same ordered deal list. The dealer cycles through all four
seats. Each team plays both sides of each deal through a one-seat rotation of all
hands, the exposed trump and the opening lead. Team A always occupies seats 0 and 2.
The arena merges parallel results in deal order.

The primary outcome is the difference in match points per game. A team earns 1
point for 61–90 card points, 2 for 91–119 and 4 for 120. A draw earns zero for
both teams. For each deal, sum the two margins and divide by two. Average these
values across deals. Card-point margins and hand wins are secondary outcomes.

The runner requests the same time per move from each agent. Fixed policies can
finish early. Hardware, thread count and scheduling affect timed searches.
The JSON records seats, seeds, budgets, totals, ordered pair scores and SHA-256
hashes of the arena, registry and participating DestrunfAI binaries and weights.
An illegal move or incomplete matchup invalidates the run.

## Extending the field

Use `--extend` with a completed tournament and list only the new agents.
For example, to add two agents to an earlier run:

```sh
python3 scripts/tournament.py --extend target/base.json --agents kitsune:pimc,suecann:pimc \
    --seed 82736421 --deals 100 --time-ms 200 --threads 4 \
    --out-json target/expanded.json --out-md target/expanded.md
```

Keep the seed, deal count, time budget and anchor unchanged. Check that the
original agents still use the same policies and weights. The runner validates
the old pairings, plays each missing pair and refits the entire field.
`previous_runs` records the configuration and hashes for each earlier run.
Its `match_count` is the length of the retained prefix in `matches`.

## Ratings and uncertainty

Only partnerships with the same agent in both seats enter the round robin.
Each match point counts as one unit of credit in a Bradley–Terry fit.
Add half a point per team per matchup to keep estimates finite at the extremes.
The rating is 1000 + 400 log10(strength / anchor strength). Random is the default
anchor. Ratings depend on the field, budget and scoring convention.

The 95% intervals are the 2.5th and 97.5th percentiles of 5,000 bootstrap
replicates. Resample whole deals within each dealer position and reuse the same
multiplicities across all matchups. Refit ratings and subtract them within each
replicate. The intervals describe variation across deals conditional on the
recorded runs. They are pointwise, with no adjustment for multiple comparisons.
An interval spanning zero leaves the direction uncertain. Establishing
non-inferiority requires a predeclared acceptable loss and a sufficiently precise
lower bound.

## Fixed partners and opponents

```sh
python3 scripts/eval_destrunfai_human.py --seed 82736420 --deals 100 --time-ms 200 --cases patient-partner aggressive-opponent --out target/partners.json
```

The script substitutes Human for Default in the designated seats, keeping
the other agents and deals fixed. It reports the paired change in net points per
game (Human minus Default). The partner case substitutes only seat 0. Opponent
cases substitute both seats on the evaluated team. Synthetic policies test
specific play styles. Measuring strength against people requires human games.
