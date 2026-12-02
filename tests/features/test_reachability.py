import unittest

import numpy as np
import pandas as pd

from databallpy.features.reachability import (
    distance_to_lens,
    first_time_reaching,
    get_defender_reachability,
    reachable_goalward_distance,
    reachable_lens,
    reaction_budgets,
)


class TestReachability(unittest.TestCase):
    def test_reachable_goalward_distance_accelerating_and_cruising(self):
        elapsed = np.array([0.0, 1.0, 2.0, 3.0])
        # v0 = 0, a = 5, v_max = 7.9 -> t_cap = 1.58 s, d_cap = 0.5 * 5 * 1.58^2 = 6.241
        dist = reachable_goalward_distance(
            elapsed, initial_goalward_speed=0.0, max_acceleration=5.0, max_speed=7.9
        )
        np.testing.assert_allclose(
            dist,
            [0.0, 2.5, 6.241 + 7.9 * (2.0 - 1.58), 6.241 + 7.9 * (3.0 - 1.58)],
            atol=1e-6,
        )

    def test_reachable_goalward_distance_starting_above_top_speed(self):
        elapsed = np.array([0.0, 1.0, 2.0])
        dist = reachable_goalward_distance(
            elapsed, initial_goalward_speed=9.0, max_acceleration=5.0, max_speed=7.9
        )
        np.testing.assert_allclose(dist, [0.0, 9.0, 18.0], atol=1e-6)

    def test_first_time_reaching_found_and_not_found(self):
        elapsed = np.array([0.0, 0.5, 1.0, 1.5])
        reachable = np.array([0.0, 2.0, 5.0, 9.0])
        self.assertAlmostEqual(
            first_time_reaching(elapsed, reachable, np.array([3.0, 3.0, 4.5, 4.5])),
            1.0,
        )
        self.assertTrue(
            np.isnan(
                first_time_reaching(
                    elapsed, reachable, np.array([20.0, 20.0, 20.0, 20.0])
                )
            )
        )

    def test_distance_to_lens_inside_boundary_and_concentric(self):
        # Concentric discs (v = 0): drift radius = 0.5*5*1^2 + 0 + 0 = 2.5, sprint radius = 7.9
        lens = reachable_lens(
            positions=np.array([[0.0, 0.0], [0.0, 0.0]]),
            velocities=np.array([[0.0, 0.0], [0.0, 0.0]]),
            top_speeds=7.9,
            horizon=1.0,
            reaction_delay=0.0,
            max_acceleration=5.0,
            velocity_margin=0.0,
            position_margin=0.0,
        )
        gaps = distance_to_lens(np.array([[1.0, 0.0], [5.5, 0.0]]), lens)
        np.testing.assert_allclose(gaps, [0.0, 3.0], atol=1e-6)

    def test_distance_to_lens_rigid_motion_invariance(self):
        positions = np.array([[1.0, -2.0], [5.0, 3.0]])
        velocities = np.array([[4.0, 1.0], [-2.0, 3.0]])
        targets = np.array([[12.0, 4.0], [-4.0, 11.0]])
        lens_base = reachable_lens(positions, velocities, 7.9, horizon=2.0)
        gaps_base = distance_to_lens(targets, lens_base)

        theta = 0.7
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        shift = np.array([17.5, -8.25])
        lens_moved = reachable_lens(
            positions @ rot.T + shift, velocities @ rot.T, 7.9, horizon=2.0
        )
        gaps_moved = distance_to_lens(targets @ rot.T + shift, lens_moved)
        np.testing.assert_allclose(gaps_moved, gaps_base, atol=1e-6)

    def test_reaction_budgets_coasting_intermediate_and_unreachable(self):
        target = np.array([10.0, 0.0])
        positions = np.array(
            [
                [0.0, 0.0],  # coasting at 5 m/s over 2 s lands directly on target
                [0.0, 6.0],  # can reach within 3 m if reacting early enough
                [-30.0, 0.0],  # unreachable in 2 s
            ]
        )
        velocities = np.array([[5.0, 0.0], [3.0, 0.0], [0.0, 0.0]])
        budgets = reaction_budgets(
            target, positions, velocities, top_speeds=7.9, horizon=2.0
        )
        self.assertAlmostEqual(budgets[0], 2.0, places=5)
        self.assertGreater(budgets[1], 0.0)
        self.assertLess(budgets[1], 2.0)
        self.assertTrue(np.isnan(budgets[2]))

    def test_get_defender_reachability_dataframe_and_nan_handling(self):
        td_frame = pd.Series(
            {
                "away_4_x": 0.0,
                "away_4_y": 0.0,
                "away_4_vx": 5.0,
                "away_4_vy": 0.0,
                "away_5_x": -30.0,
                "away_5_y": 0.0,
                "away_5_vx": 0.0,
                "away_5_vy": 0.0,
                "away_6_x": np.nan,
                "away_6_y": 1.0,
                "away_6_vx": 0.0,
                "away_6_vy": 0.0,
            }
        )
        df = get_defender_reachability(
            td_frame,
            defender_columns=["away_4", "away_5", "away_6"],
            target_xy=(10.0, 0.0),
            horizon=2.0,
        )
        self.assertEqual(list(df.index), ["away_4", "away_5", "away_6"])
        self.assertTrue(bool(df.loc["away_4", "is_reachable"]))
        self.assertAlmostEqual(df.loc["away_4", "reach_gap_m"], 0.0, places=5)
        self.assertAlmostEqual(df.loc["away_4", "reaction_budget_s"], 2.0, places=5)
        self.assertFalse(bool(df.loc["away_5", "is_reachable"]))
        self.assertTrue(np.isnan(df.loc["away_5", "reaction_budget_s"]))
        self.assertFalse(bool(df.loc["away_6", "is_reachable"]))
        self.assertTrue(np.isnan(df.loc["away_6", "reach_gap_m"]))
