import unittest

import numpy as np

from tournament import analyze, bootstrap_counts, extend_schedule, ratings


class TournamentTests(unittest.TestCase):
    def test_extend_round_robin(self):
        config = dict(agents=["a", "random"], anchor="random", seed=42, deals=8, time_ms=200)
        match = dict(seats=["a", "random"] * 2, seed=42, duplicate=True, time_ms=200, games=16,
                     wins=[8, 8], draws=0, match_points=[8, 8], card_points=[960, 960],
                     pair_match_points=[[1, 1]] * 8, pair_mp_diffs=[0] * 8, pair_card_diffs=[0] * 8)
        previous = dict(config=config, matches=[match])
        expanded = dict(config, agents=["a", "random", "b", "c"])
        self.assertCountEqual(extend_schedule(expanded, previous),
                              [("a", "b"), ("a", "c"), ("random", "b"), ("random", "c"), ("b", "c")])
        with self.assertRaises(ValueError):
            extend_schedule(dict(expanded, seed=43), previous)
        for matches in ([], [match, match], [dict(match, pair_mp_diffs=[1] * 8)]):
            with self.assertRaises(ValueError):
                extend_schedule(expanded, dict(previous, matches=matches))

    def test_dealer_balance(self):
        counts = bootstrap_counts(101, seed=121)
        for seat in range(4):
            self.assertTrue(np.all(counts[:, seat::4].sum(axis=1) == len(range(seat, 101, 4))))

    def test_rating_scale_and_reversal(self):
        points = np.array([[[0, 5], [5, 0]], [[0, 20], [0, 0]], [[0, 0], [20, 0]]])
        elo = ratings(points, anchor=1)
        gap = 400 * np.log10(20.5 / 0.5)
        np.testing.assert_allclose(elo[:, 1], 1000)
        np.testing.assert_allclose(elo[:, 0], [1000, 1000 + gap, 1000 - gap])

    def test_shared_deals_preserve_identical_performance(self):
        agents = ["a", "b", "anchor"]
        config = dict(agents=agents, anchor="anchor", deals=8, seed=42)
        matches = []
        for a, b in (("a", "b"), ("a", "anchor"), ("b", "anchor")):
            points = [[1, 1]] * 8 if b == "b" else [[2, 0]] * 4 + [[0, 2]] * 4
            matches.append({"seats": [a, b, a, b], "pair_match_points": points,
                            "pair_card_diffs": [20 * (x - y) for x, y in points]})
        analysis = analyze({"config": config, "matches": matches})
        direct, first, _ = analysis["comparisons"]
        np.testing.assert_allclose(direct["elo_difference"]["ci95"], [0, 0], atol=1e-8)
        self.assertGreater(first["match_margin"]["ci95"][1], 0)
        self.assertLessEqual(first["match_margin"]["ci95"][1], 1)
