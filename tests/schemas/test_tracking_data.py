import importlib.util
import math
import os
import unittest

import numpy as np
import pandas as pd
import pytest

from databallpy.features.pressure import (
    calculate_l,
    calculate_variable_dfront,
    calculate_z,
)
from databallpy.schemas.tracking_data import (
    TrackingData,
    TrackingDataSchema,
    check_all_locations,
)
from databallpy.utils.get_game import get_game, get_saved_game
from databallpy.utils.utils import MISSING_INT
from databallpy.utils.warnings import DataBallPyWarning
from tests.pandas_testing import assert_frame_equal, assert_series_equal


class TestTrackingDataSchema(unittest.TestCase):
    def setUp(self):
        base_path = os.path.join("tests", "test_data")

        td_tracab_loc = os.path.join(base_path, "tracab_td_test.dat")
        md_tracab_loc = os.path.join(base_path, "tracab_metadata_test.xml")
        ed_opta_loc = os.path.join(base_path, "f24_test.xml")
        md_opta_loc = os.path.join(base_path, "f7_test.xml")
        self.td_provider = "tracab"
        self.ed_provider = "opta"

        self.expected_game_tracab_opta = get_game(
            tracking_data_loc=td_tracab_loc,
            tracking_metadata_loc=md_tracab_loc,
            tracking_data_provider="tracab",
            event_data_loc=ed_opta_loc,
            event_metadata_loc=md_opta_loc,
            event_data_provider="opta",
            check_quality=False,
        )

    def test_state(self):
        state = self.expected_game_tracab_opta.tracking_data.__getstate__()
        state["_provider"] = "other_provider"
        new_game = self.expected_game_tracab_opta.copy()
        new_game.tracking_data.__setstate__(state)
        self.assertEqual(new_game.tracking_data.provider, "other_provider")
        self.assertEqual(new_game.tracking_data.frame_rate, 25)

    def test_tracking_data_provider_setter(self):
        df = TrackingData()
        with self.assertRaises(AttributeError):
            df.provider = "new_provider"

    def test_frame_rate_setter(self):
        df = TrackingData()
        with self.assertRaises(AttributeError):
            df.frame_rate = "new_provider"

    def test_check_ball_status(self):
        td_changed = self.expected_game_tracab_opta.tracking_data.copy()
        td_changed["ball_status"] = ["dead", "dead", "dead", "dead", "alive"]

        with self.assertWarns(DataBallPyWarning):
            TrackingDataSchema.validate(td_changed)

    def test_check_first_frame(self):
        td_changed = self.expected_game_tracab_opta.tracking_data.copy()
        td_changed["ball_x"] += 10.0

        with self.assertWarns(DataBallPyWarning):
            TrackingDataSchema.validate(td_changed)


class TestTrackingData(unittest.TestCase):
    def setUp(self):
        self.vel_intervals = ((-1, 13), (30, 17))
        self.acc_intervals = ((37, 15), (0, 0.75))
        self.td_covered_distance = TrackingData(
            {
                "home_1_x": [10, 20, -30, 40, np.nan, 60],
                "home_1_y": [5, 12, -20, 30, np.nan, 60],
                "home_1_vx": [10, -20, 10, np.nan, 10, np.nan],
                "home_1_vy": [7, -12.5, 9, np.nan, 15, np.nan],
                "home_1_velocity": [
                    np.sqrt(149),
                    np.sqrt(556.25),
                    np.sqrt(181),
                    np.nan,
                    np.sqrt(325),
                    np.nan,
                ],
                "home_1_ax": [-30, 0, np.nan, 0, np.nan, np.nan],
                "home_1_ay": [-19.5, 1, np.nan, 3, np.nan, np.nan],
                "home_1_acceleration": [np.sqrt(1280.25), 1, np.nan, 3, np.nan, np.nan],
                "away_2_x": [2, 3, 1, 1, 3, 2],
                "away_2_y": [1, 2, 3, 4, 5, 6],
                "away_2_vx": [2, 3, 1, 1, 3, 2],
                "away_2_vy": [1, 1, 1, 1, 1, 1],
                "away_2_velocity": [
                    np.sqrt(5),
                    np.sqrt(10),
                    np.sqrt(2),
                    np.sqrt(2),
                    np.sqrt(10),
                    np.sqrt(5),
                ],
                "away_2_ax": [1, -0.5, -1, 1, 0.5, -1],
                "away_2_ay": [0, 0, 0, 0, 0, 0],
                "away_2_acceleration": [1, 0.5, 1, 1, 0.5, 1],
            },
            provider="test",
            frame_rate=1,
        )

        self.expected_total_distance = pd.DataFrame(
            index=["away_2", "home_1"],
            data={
                "total_distance": [
                    np.sqrt(5)
                    + np.sqrt(10)
                    + np.sqrt(2)
                    + np.sqrt(2)
                    + np.sqrt(10)
                    + np.sqrt(5),
                    np.sqrt(149) + np.sqrt(556.25) + np.sqrt(181) + np.sqrt(325),
                ],
                "total_distance_velocity_-1_13": [
                    np.sqrt(5)
                    + np.sqrt(10)
                    + np.sqrt(2)
                    + np.sqrt(2)
                    + np.sqrt(10)
                    + np.sqrt(5),
                    np.sqrt(149),
                ],
                "total_distance_velocity_17_30": [
                    0,
                    np.sqrt(556.25) + np.sqrt(325),
                ],
                "total_distance_acceleration_15_37": [
                    0,
                    np.sqrt(149),
                ],
                "total_distance_acceleration_0_0.75": [np.sqrt(10) + np.sqrt(10), 0],
            },
        )
        self.td_diff = TrackingData(
            {
                "home_1_x": [10, 20, -30, 40, np.nan, 60],
                "home_1_y": [5, 12, -20, 30, np.nan, 60],
                "home_1_vx": [1, 2, 5, 1, np.nan, -3.0],
                "home_1_vy": [1, 2, -5, 1, np.nan, 1.0],
                "home_1_velocity": [
                    np.sqrt(2),
                    np.sqrt(8),
                    np.sqrt(25),
                    np.sqrt(2),
                    np.nan,
                    np.sqrt(10),
                ],
            },
            provider="test",
            frame_rate=1,
        )
        self.expected_output_vel = TrackingData(
            {
                "home_1_x": [10, 20, -30, 40, np.nan, 60],
                "home_1_y": [5, 12, -20, 30, np.nan, 60],
                "home_1_vx": [10.0, -20.0, 10.0, np.nan, 10.0, np.nan],
                "home_1_vy": [7.0, -12.5, 9.0, np.nan, 15.0, np.nan],
                "home_1_velocity": [
                    np.sqrt(149),
                    np.sqrt(400 + 12.5**2),
                    np.sqrt(181),
                    np.nan,
                    np.sqrt(325),
                    np.nan,
                ],
            },
            provider="test",
            frame_rate=1,
        )

        self.expected_output_acc = TrackingData(
            {
                "home_1_x": [10, 20, -30, 40, np.nan, 60],
                "home_1_y": [5, 12, -20, 30, np.nan, 60],
                "home_1_vx": [1, 2, 5, 1, np.nan, -3.0],
                "home_1_vy": [1, 2, -5, 1, np.nan, 1.0],
                "home_1_velocity": [
                    np.sqrt(2),
                    np.sqrt(8),
                    np.sqrt(25),
                    np.sqrt(2),
                    np.nan,
                    np.sqrt(10),
                ],
                "home_1_ax": [1.0, 2.0, -0.5, np.nan, -2.0, np.nan],
                "home_1_ay": [1.0, -3, -0.5, np.nan, 0.0, np.nan],
                "home_1_acceleration": [
                    np.sqrt(2),
                    np.sqrt(13),
                    np.sqrt(0.5),
                    np.nan,
                    np.sqrt(4),
                    np.nan,
                ],
            },
            provider="test",
            frame_rate=1,
        )
        self.td_pitch_control = TrackingData(
            {
                "home_1_x": [1.0, 1.0],
                "home_1_y": [2.0, 2.0],
                "home_1_vx": [0.5, 0.5],
                "home_1_vy": [0.5, 2.0],
                "away_1_x": [3.0, 4.0],
                "away_1_y": [4.0, 3.0],
                "away_1_vx": [0.5, 6.0],
                "away_1_vy": [0.5, 5.0],
                "ball_x": [5.0, 22],
                "ball_y": [6.0, 22],
                "home_2_x": [23.0, 19.0],
                "home_2_y": [42.0, 12.0],
                "home_2_vx": [np.nan, 12.0],
                "home_2_vy": [np.nan, -8.0],
                "home_3_x": [-23.0, 21],
                "home_3_y": [-42.0, 1],
                "home_3_vx": [11, -6.5],
                "home_3_vy": [2, 2.22],
            },
            index=[0, 1],
            provider="test",
            frame_rate=1,
        )

        self.td_pressure = TrackingData(
            {
                "home_1_x": [1.0],
                "home_1_y": [1.0],
                "away_1_x": [2.0],
                "away_1_y": [2.0],
                "away_2_x": [3.0],
                "away_2_y": [3.0],
                "away_3_x": [40.0],
                "away_3_y": [30.0],
            },
            provider="test",
            frame_rate=1,
        )

        self.frame_pressure = pd.Series(
            {
                "home_1_x": 1.0,
                "home_1_y": 1.0,
                "away_1_x": 2.0,
                "away_1_y": 2.0,
                "away_2_x": 3.0,
                "away_2_y": 3.0,
                "away_3_x": 40.0,
                "away_3_y": 30.0,
            }
        )

        self.td_team_possession = TrackingData(
            {
                "event_id": [MISSING_INT, 1, 6, MISSING_INT, 8, MISSING_INT],
                "team_possession": [None, None, None, None, None, None],
            },
            provider="test",
            frame_rate=1,
        )

        self.event_data = pd.DataFrame(
            {
                "event_id": [1, 3, 6, 7, 8],
                "databallpy_event": ["pass", "tackle", "pass", "interception", "pass"],
                "team_id": [1, 2, 1, 2, 2],
                "is_successful": [1, 1, 1, 1, 1],
            }
        )

    def test_get_total_distance(self):
        tracking_data = self.td_covered_distance.copy().drop(
            columns=[
                col
                for col in self.td_covered_distance.columns
                if "_ax" in col or "_ay" in col or "acceleration" in col
            ]
        )
        expected_output_df = self.expected_total_distance.copy()
        expected_output_df.drop(
            columns=[
                col
                for col in expected_output_df.columns
                if "velocity" in col or "acceleration" in col
            ],
            inplace=True,
        )
        output = tracking_data.get_covered_distance(["home_1", "away_2"])
        assert_frame_equal(output, expected_output_df)

        output2 = tracking_data.get_covered_distance(["home_1"], start_idx=5)
        expected_output_df2 = pd.DataFrame(
            index=["home_1"],
            data={
                "total_distance": [0.0],
            },
        )
        assert_frame_equal(output2, expected_output_df2)

    def test_get_total_and_vel_distance(self):
        tracking_data = self.td_covered_distance.copy()
        expected_output_df = self.expected_total_distance.copy()
        expected_output_df.drop(
            columns=[col for col in expected_output_df.columns if "acceleration" in col],
            inplace=True,
        )
        output = tracking_data.get_covered_distance(
            ["home_1", "away_2"],
            velocity_intervals=self.vel_intervals,
        )
        assert_frame_equal(output, expected_output_df)

    def test_get_total_and_vel_and_acc_distance(self):
        tracking_data = self.td_covered_distance.copy()
        output = tracking_data.get_covered_distance(
            ["home_1", "away_2"],
            velocity_intervals=self.vel_intervals,
            acceleration_intervals=self.acc_intervals,
        )
        assert_frame_equal(output, self.expected_total_distance)

    def test_get_covered_distance_wrong_input(self):
        tracking_data = self.td_covered_distance.copy()
        tracking_data.drop(columns=["home_1_velocity"], inplace=True)
        with self.assertRaises(ValueError):
            tracking_data.get_covered_distance(["home_1", "away_2"])

        tracking_data = self.td_covered_distance.copy()
        tracking_data.drop(columns=["home_1_ax"], inplace=True)
        with self.assertRaises(ValueError):
            tracking_data.get_covered_distance(
                ["home_1", "away_2"],
                velocity_intervals=self.vel_intervals,
                acceleration_intervals=self.acc_intervals,
            )

        tracking_data = self.td_covered_distance.copy()
        with self.assertRaises(TypeError):
            players = "home_1"
            tracking_data.get_covered_distance(players, 1)

        with self.assertRaises(TypeError):
            players = ["home_1", 123]
            tracking_data.get_covered_distance([players], 1)

        with self.assertRaises(ValueError):
            tracking_data.get_covered_distance(
                ["home_1", "away_2"],
                start_idx=5,
                end_idx=3,
            )

        with self.assertRaises(ValueError):
            tracking_data.get_covered_distance(
                ["home_1", "away_2"],
                start_idx=5,
                end_idx=6,
            )

        with self.assertRaises(TypeError):
            tracking_data.get_covered_distance(
                ["home_1", "away_2"],
                start_idx=5.0,
                end_idx=6,
            )

    def test_add_velocity(self):
        tracking_data = self.td_diff.copy()
        tracking_data.add_velocity(["home_1"], allow_overwrite=True)
        assert_frame_equal(tracking_data, self.expected_output_vel)

        with self.assertRaises(ValueError):
            tracking_data.add_velocity(["home_1"], filter_type="test")

    def test_add_velocity_and_acceleration_non_default_index(self):
        # e.g. only the second half: td[td["period_id"] == 2]
        x = np.array([0.0, 1, 3, 6, 10, 15, 21, 28, 36, 45])
        tracking_data = TrackingData(
            {"home_1_x": x, "home_1_y": np.zeros(len(x))},
            provider="test",
            frame_rate=1,
        )
        for selection in [
            tracking_data.iloc[3:].copy(),  # overlaps 0..6 with a RangeIndex
            tracking_data.iloc[7:].copy(),  # no overlap with a RangeIndex
        ]:
            expected = selection.reset_index(drop=True)
            expected.add_velocity("home_1")
            expected.add_acceleration("home_1")
            expected.index = selection.index

            selection.add_velocity("home_1")
            selection.add_acceleration("home_1")

            np.testing.assert_allclose(
                selection["home_1_velocity"], np.gradient(selection["home_1_x"])
            )
            self.assertFalse(selection["home_1_acceleration"].isna().any())
            assert_frame_equal(selection, expected)

    def test_get_acceleration(self):
        tracking_data = self.td_diff.copy()
        tracking_data.drop(columns=["home_1_vx"], inplace=True)
        with self.assertRaises(ValueError):
            tracking_data.add_acceleration(["home_1"])

        tracking_data = self.td_diff.copy()
        tracking_data.add_acceleration("home_1")
        assert_frame_equal(tracking_data, self.expected_output_acc)

        with self.assertRaises(ValueError):
            tracking_data.add_acceleration(["home_1"], filter_type="wrong")

    def test_filter_tracking_data_input_types(self):
        tracking_data = TrackingData(
            {
                "home_1_x": [10, 20, -30, 40, np.nan, 60],
                "home_1_y": [5, 12, -20, 30, np.nan, 60],
                "ball_x": [10, 20, -30, 40, np.nan, 60],
                "ball_y": [5, 12, -20, 30, np.nan, 60],
                "away_13_x": [10, 20, -30, 40, np.nan, 60],
                "away_13_y": [5, 12, -20, 30, np.nan, 60],
            },
            provider="test",
            frame_rate=1,
        )

        with self.assertRaises(ValueError):
            tracking_data.filter_tracking_data(column_ids=[])
        with self.assertRaises(TypeError):
            tracking_data.filter_tracking_data(column_ids="home_1", inplace="True")
        with self.assertRaises(TypeError):
            tracking_data.filter_tracking_data(column_ids="home_1", window_length=3.5)
        with self.assertRaises(TypeError):
            tracking_data.filter_tracking_data(column_ids="home_1", polyorder=2.5)
        with self.assertRaises(ValueError):
            tracking_data.filter_tracking_data(
                column_ids="home_1", filter_type="invalid"
            )

    def test_filter_tracking_data_ma(self):
        tracking_data = TrackingData(
            {
                "home_1_x": [10, 20, -30, 40, np.nan, 60],
                "home_1_y": [5, 12, -20, 30, np.nan, 60],
                "ball_x": [10, 20, -30, 40, np.nan, 60],
                "ball_y": [5, 12, -20, 30, np.nan, 60],
                "away_13_x": [10, 20, -30, 40, np.nan, 60],
                "away_13_y": [5, 12, -20, 30, np.nan, 60],
            },
            provider="test",
            frame_rate=1,
        )

        tracking_data.filter_tracking_data(
            column_ids=["ball"],
            filter_type="moving_average",
            window_length=2,
        )

        expected_output = TrackingData(
            {
                "home_1_x": [10, 20, -30, 40, np.nan, 60],
                "home_1_y": [5, 12, -20, 30, np.nan, 60],
                "ball_x": [5, 15, -5, 5, np.nan, np.nan],
                "ball_y": [2.5, 8.5, -4, 5, np.nan, np.nan],
                "away_13_x": [10, 20, -30, 40, np.nan, 60],
                "away_13_y": [5, 12, -20, 30, np.nan, 60],
            },
            provider="test",
            frame_rate=1,
        )
        assert_frame_equal(tracking_data, expected_output)

    def test_filter_tracking_data_sg(self):
        tracking_data = TrackingData(
            {
                "home_1_x": [10, 20, -30, 40, np.nan, 60],
                "home_1_y": [5, 12, -20, 30, np.nan, 60],
                "ball_x": [10, 20, -30, 40, np.nan, 60],
                "ball_y": [5, 12, -20, 30, np.nan, 60],
                "away_13_x": [10, 20, -30, 40, np.nan, 60],
                "away_13_y": [5, 12, -20, 30, np.nan, 60],
            },
            provider="test",
            frame_rate=1,
        )

        tracking_data.filter_tracking_data(
            column_ids=["ball"],
            filter_type="savitzky_golay",
            window_length=3,
            polyorder=1,
        )

        expected_output = TrackingData(
            {
                "home_1_x": [10, 20, -30, 40, np.nan, 60],
                "home_1_y": [5, 12, -20, 30, np.nan, 60],
                "ball_x": [20, 0, 10, 20.0, np.nan, 60.0],
                "ball_y": [11.5, -1, 7.33, 18.33, np.nan, 60.0],
                "away_13_x": [10, 20, -30, 40, np.nan, 60],
                "away_13_y": [5, 12, -20, 30, np.nan, 60],
            },
            provider="test",
            frame_rate=1,
        )

        assert_frame_equal(tracking_data, expected_output)

    def test_filter_tracking_data_player_columns(self):
        raw = {
            "home_1_x": [10, 20, -30, 40, np.nan, 60],
            "home_1_y": [5, 12, -20, 30, np.nan, 60],
            "ball_x": [10, 20, -30, 40, np.nan, 60],
            "ball_y": [5, 12, -20, 30, np.nan, 60],
            "away_13_x": [10, 20, -30, 40, np.nan, 60],
            "away_13_y": [5, 12, -20, 30, np.nan, 60],
        }
        filtered = {
            "savitzky_golay": {
                "x": [20, 0, 10, 20.0, np.nan, 60.0],
                "y": [11.5, -1, 7.33, 18.33, np.nan, 60.0],
            },
            "moving_average": {
                "x": [5, 15, -5, 5, np.nan, np.nan],
                "y": [2.5, 8.5, -4, 5, np.nan, np.nan],
            },
        }
        for filter_type, kwargs in [
            ("savitzky_golay", {"window_length": 3, "polyorder": 1}),
            ("moving_average", {"window_length": 2}),
        ]:
            tracking_data = TrackingData(raw, provider="test", frame_rate=1)
            tracking_data.filter_tracking_data(
                column_ids=["home_1", "away_13"], filter_type=filter_type, **kwargs
            )

            expected_output = TrackingData(
                {
                    "home_1_x": filtered[filter_type]["x"],
                    "home_1_y": filtered[filter_type]["y"],
                    "ball_x": raw["ball_x"],
                    "ball_y": raw["ball_y"],
                    "away_13_x": filtered[filter_type]["x"],
                    "away_13_y": filtered[filter_type]["y"],
                },
                provider="test",
                frame_rate=1,
            )
            assert_frame_equal(tracking_data, expected_output)

    def test_approximate_voronoi(self):
        tracking_data = self.td_pitch_control.copy()

        output_dists, output_col_ids = tracking_data.get_approximate_voronoi(
            [20, 20], 5, 3
        )

        assert output_dists.shape == output_col_ids.shape == (2, 3, 5)

        expected_dists = np.array(
            [
                [
                    [12.494443, 10.005554, 8.724168, 9.171211, 11.140516],
                    [9.219544, 5.3851647, 2.236068, 3.6055512, 6.4031243],
                    [10.137938, 6.839428, 4.013865, 2.8480012, 5.6666665],
                ],
                [
                    [12.494443, 10.005554, 8.724168, 9.171211, 10.46157],
                    [9.219544, 5.3851647, 2.236068, 3.0, 5.0],
                    [10.137938, 6.839428, 4.772607, 3.6666667, 5.4262733],
                ],
            ]
        )
        expected_col_ids = np.array(
            [
                [
                    ["home_1", "home_1", "home_1", "home_1", "home_1"],
                    ["home_1", "home_1", "home_1", "home_1", "away_1"],
                    ["home_1", "home_1", "away_1", "away_1", "away_1"],
                ],
                [
                    ["home_1", "home_1", "home_1", "home_1", "away_1"],
                    ["home_1", "home_1", "home_1", "away_1", "away_1"],
                    ["home_1", "home_1", "home_1", "away_1", "away_1"],
                ],
            ],
            dtype="U7",
        )
        np.testing.assert_array_equal(output_col_ids, expected_col_ids)
        np.testing.assert_array_almost_equal(output_dists, expected_dists)

        dists, col_ids = tracking_data.get_approximate_voronoi(
            [20, 20], 5, 3, start_idx=0, end_idx=0
        )

        assert dists.shape == col_ids.shape == (3, 5)
        np.testing.assert_array_equal(col_ids, expected_col_ids[0])
        np.testing.assert_array_almost_equal(dists, expected_dists[0])

    def test_get_pitch_control_period(self):
        tracking_data = self.td_pitch_control.copy()
        output = tracking_data.get_pitch_control([106, 68], 100, 50)
        self.assertIsInstance(output, np.ndarray)
        self.assertEqual(output.shape, (2, 50, 100))

    def test_get_individual_player_possession(self):
        tracking_data = TrackingData(
            {
                "ball_x": [0, 0, 5, 10, 10, 11, 22, 24, 26, 26],
                "ball_y": [0, 0, 5, 10, 10, 10, 10, 10, 10, 15],
                "home_1_x": [0, 0, 5, 0, 0, 0, 0, 0, 26, 0],
                "home_1_y": [0, 0, 5, 0, 0, 0, 0, 0, 10.5, 0],
                "away_1_x": [0.5, 0.5, 0.5, 0.5, 10, 11, 18, 24, 26, 26],
                "away_1_y": [0.5, 0.5, 0.5, 0.5, 10, 10, 10, 10, 10, 15],
                "ball_status": [
                    "dead",
                    "alive",
                    "alive",
                    "alive",
                    "alive",
                    "alive",
                    "alive",
                    "alive",
                    "alive",
                    "alive",
                ],
            },
            provider="test",
            frame_rate=1,
        )
        tracking_data.add_velocity("ball")

        expected_possession = np.array(
            [
                None,
                "home_1",
                None,
                None,
                "away_1",
                "away_1",
                "away_1",
                "away_1",
                "away_1",
                None,
            ]
        )

        assert "player_possession" not in tracking_data.columns
        tracking_data.add_individual_player_possession()
        assert "player_possession" in tracking_data.columns
        assert_series_equal(
            tracking_data["player_possession"],
            pd.Series(expected_possession, dtype=object, name="player_possession"),
        )

        with self.assertRaises(ValueError):
            tracking_data.add_individual_player_possession(
                tracking_data.drop(columns=["ball_velocity"], inplace=True)
            )

    def test_get_pressure_on_player_specified_d_front(self):
        tracking_data = self.td_pressure.copy()
        d_front = calculate_variable_dfront(
            self.frame_pressure, "home_1", max_d_front=9, pitch_length=100.0
        )
        z1 = calculate_z(self.frame_pressure, "home_1", "away_1", pitch_length=100.0)
        z2 = calculate_z(self.frame_pressure, "home_1", "away_2", pitch_length=100.0)
        l1 = calculate_l(d_back=3.0, d_front=d_front, z=z1)
        l2 = calculate_l(d_back=3.0, d_front=d_front, z=z2)
        dist1 = math.dist([1, 1], [2, 2])
        dist2 = math.dist([1, 1], [3, 3])

        pres1 = (1 - dist1 / l1) ** 1.75 * 100
        pres2 = (1 - dist2 / l2) ** 1.75 * 100
        expected_pressure = pres1 + pres2

        result = tracking_data.get_pressure_on_player(
            index=0,
            column_id="home_1",
            pitch_size=[100.0, 50.0],
            d_front="variable",
            d_back=3.0,
            q=1.75,
        )
        self.assertAlmostEqual(result, expected_pressure, places=4)

        with self.assertRaises(ValueError):
            tracking_data.get_pressure_on_player(
                index=100,
                column_id="home_1",
                pitch_size=[100.0, 50.0],
                d_front="variable",
                d_back=3.0,
                q=1.75,
            )

    def test_get_pressure_on_player_variable_d_front(self):
        tracking_data = self.td_pressure.copy()
        z1 = calculate_z(self.frame_pressure, "home_1", "away_1", pitch_length=100.0)
        z2 = calculate_z(self.frame_pressure, "home_1", "away_2", pitch_length=100.0)
        l1 = calculate_l(d_back=3.0, d_front=9.0, z=z1)
        l2 = calculate_l(d_back=3.0, d_front=9.0, z=z2)
        dist1 = math.dist([1, 1], [2, 2])
        dist2 = math.dist([1, 1], [3, 3])

        pres1 = (1 - dist1 / l1) ** 1.75 * 100
        pres2 = (1 - dist2 / l2) ** 1.75 * 100
        expected_pressure = pres1 + pres2

        result = tracking_data.get_pressure_on_player(
            index=0,
            column_id="home_1",
            pitch_size=[100.0, 50.0],
            d_front=9.0,
            d_back=3.0,
            q=1.75,
        )
        self.assertAlmostEqual(result, expected_pressure, places=4)

    def get_pressure_on_player_wrong_input(self):
        tracking_data: TrackingData = self.td_pressure.copy()
        with self.assertRaises(ValueError):
            tracking_data.get_pressure_on_player(
                index=-100,
                column_id="home_1",
                pitch_size=[100.0, 50.0],
                d_front=9.0,
                d_back=3.0,
                q=1.75,
            )

    def test_add_team_possession(self):
        tracking_data = self.td_team_possession.copy()

        tracking_data.add_team_possession(self.event_data, 1)
        self.assertEqual(
            tracking_data["team_possession"].tolist(),
            ["home", "home", "home", "home", "away", "away"],
        )
        assert not tracking_data.equals(self.td_team_possession)

    def test_add_team_possession_no_event_id(self):
        tracking_data = self.td_team_possession.copy()
        with self.assertRaises(ValueError):
            tracking_data.add_team_possession(self.event_data, 22)

        tracking_data.drop(columns=["event_id"], inplace=True)
        with self.assertRaises(ValueError):
            tracking_data.add_team_possession(self.event_data, 1)

        with self.assertWarns(DataBallPyWarning):
            tracking_data.loc[:, "team_possession"] = [
                "home",
                "home",
                "home",
                "home",
                "away",
                "away",
            ]
            tracking_data.add_team_possession(self.event_data, 1)

    def test_check_all_locations(self):
        td = pd.DataFrame(
            {
                "home_1_x": [1, 2, 3.0],
                "home_1_y": [2, 3.0, 4],
                "away_3_x": [3, 3, 3.0],
                "away_3_y": [4, 5, 2.0],
            }
        )

        with self.assertWarns(DataBallPyWarning):
            check_all_locations(td.drop(columns=["away_3_y"]))

        with self.assertWarns(DataBallPyWarning):
            td_x = td.copy()
            td_x.loc[0, "home_1_x"] = -70
            check_all_locations(td_x)

        with self.assertWarns(DataBallPyWarning):
            td_y = td.copy()
            td_y.loc[1, "away_3_y"] = 55
            check_all_locations(td_y)

    def test_to_long_format(self):
        td_wide = self.td_pitch_control.copy()
        td_wide["frame"] = [1, 2]
        td_wide["info_col"] = "info"

        expected = pd.DataFrame(
            {
                "frame": [1, 2] * 5,
                "column_id": [
                    i
                    for i in ["ball", "home_1", "away_1", "home_2", "home_3"]
                    for _ in range(2)
                ],
                "x": [5.0, 22, 1.0, 1.0, 3.0, 4.0, 23, 19, -23, 21],
                "y": [6.0, 22, 2.0, 2.0, 4.0, 3.0, 42.0, 12.0, -42, 1],
                "vx": [np.nan, np.nan, 0.5, 0.5, 0.5, 6, np.nan, 12, 11, -6.5],
                "vy": [np.nan, np.nan, 0.5, 2, 0.5, 5.0, np.nan, -8, 2.0, 2.22],
                "info_col": ["info"] * 10,
            }
        )

        res_long = td_wide.to_long_format()

        assert_frame_equal(res_long, expected)
        assert not isinstance(res_long, TrackingData)

    @pytest.mark.xfail(
        int(pd.__version__.split(".")[0]) >= 3,
        reason="accessible-space ignores offside players with pandas >= 3",
    )
    def test_dangerous_accessible_space(self):
        # This test case is adapted from the accessible_space package
        td_das = TrackingData(
            {
                "frame": list(range(20)),
                "ball_status": ["alive"] * 20,
                "period_id": [0] * 20,
                "ball_x": [
                    1.0,
                    1.1,
                    1.2,
                    1.3,
                    1.4,
                    1.5,
                    1.6,
                    1.7,
                    1.8,
                    1.9,
                    2.0,
                    2.1,
                    2.2,
                    2.3,
                    2.4,
                    2.5,
                    2.6,
                    2.7,
                    2.8,
                    2.9,
                ],
                "ball_y": [0.0] * 20,
                "ball_vx": [0.1] * 20,
                "ball_vy": [0.0] * 20,
                "home_1_x": [
                    -0.1,
                    0.0,
                    0.1,
                    0.2,
                    0.3,
                    0.4,
                    0.5,
                    0.6,
                    0.7,
                    0.8,
                    0.9,
                    1.0,
                    1.1,
                    1.2,
                    1.3,
                    1.4,
                    1.5,
                    1.6,
                    1.7,
                    1.8,
                ],
                "home_1_y": [
                    0.00,
                    0.05,
                    0.10,
                    0.15,
                    0.20,
                    0.25,
                    0.30,
                    0.35,
                    0.40,
                    0.45,
                    0.50,
                    0.55,
                    0.60,
                    0.65,
                    0.70,
                    0.75,
                    0.80,
                    0.85,
                    0.90,
                    0.95,
                ],
                "home_1_vx": [0.1] * 20,
                "home_1_vy": [0.05] * 20,
                "home_2_x": [
                    25.0,
                    25.2,
                    25.4,
                    25.6,
                    25.8,
                    26.0,
                    26.2,
                    26.4,
                    26.6,
                    26.8,
                    27.0,
                    27.2,
                    27.4,
                    27.6,
                    27.8,
                    28.0,
                    28.2,
                    28.4,
                    28.6,
                    28.8,
                ],
                "home_2_y": [
                    31.00,
                    30.90,
                    30.80,
                    30.70,
                    30.60,
                    30.50,
                    30.40,
                    30.30,
                    30.20,
                    30.10,
                    30.00,
                    29.90,
                    29.80,
                    29.70,
                    29.60,
                    29.50,
                    29.40,
                    29.30,
                    29.20,
                    29.10,
                ],
                "home_2_vx": [0.2] * 20,
                "home_2_vy": [-0.10] * 20,
                "home_3_x": [
                    -15.0,
                    -14.7,
                    -14.4,
                    -14.1,
                    -13.8,
                    -13.5,
                    -13.2,
                    -12.9,
                    -12.6,
                    -12.3,
                    -12.0,
                    -11.7,
                    -11.4,
                    -11.1,
                    -10.8,
                    -10.5,
                    -10.2,
                    -9.9,
                    -9.6,
                    -9.3,
                ],
                "home_3_y": [
                    14.00,
                    14.10,
                    14.20,
                    14.30,
                    14.40,
                    14.50,
                    14.60,
                    14.70,
                    14.80,
                    14.90,
                    15.00,
                    15.10,
                    15.20,
                    15.30,
                    15.40,
                    15.50,
                    15.60,
                    15.70,
                    15.80,
                    15.90,
                ],
                "home_3_vx": [0.3] * 20,
                "home_3_vy": [0.10] * 20,
                "away_1_x": [
                    0.0,
                    0.2,
                    0.4,
                    0.6,
                    0.8,
                    1.0,
                    1.2,
                    1.4,
                    1.6,
                    1.8,
                    2.0,
                    2.2,
                    2.4,
                    2.6,
                    2.8,
                    3.0,
                    3.2,
                    3.4,
                    3.6,
                    3.8,
                ],
                "away_1_y": [-10.0] * 20,
                "away_1_vx": [0.2] * 20,
                "away_1_vy": [0.0] * 20,
                "away_2_x": [
                    15.0,
                    14.8,
                    14.6,
                    14.4,
                    14.2,
                    14.0,
                    13.8,
                    13.6,
                    13.4,
                    13.2,
                    13.0,
                    12.8,
                    12.6,
                    12.4,
                    12.2,
                    12.0,
                    11.8,
                    11.6,
                    11.4,
                    11.2,
                ],
                "away_2_y": [10.0] * 20,
                "away_2_vx": [-0.2] * 20,
                "away_2_vy": [0.0] * 20,
                "player_possession": ["home"] * 20,
            }
        )
        td_das.add_dangerous_accessible_space(mask=td_das["frame"] >= 0)

        self.assertEqual(td_das.shape[0], 20)
        self.assertGreater(
            td_das["dangerous_accessible_space"].iloc[5],
            td_das["dangerous_accessible_space"].iloc[0],
        )
        self.assertLess(td_das["dangerous_accessible_space"].iloc[5], 1.0)

        with self.assertRaises(ValueError):
            td_das.drop(columns=["away_1_vx"]).add_dangerous_accessible_space(
                mask=td_das["frame"] >= 0
            )

        with self.assertRaises(ValueError):
            td_das.drop(columns=["player_possession"]).add_dangerous_accessible_space(
                mask=td_das["frame"] >= 0
            )

    @staticmethod
    def _get_td_das(index):
        return TrackingData(
            {
                "frame": [10, 11, 12],
                "ball_status": ["alive"] * 3,
                "period_id": [1] * 3,
                "ball_x": [1.0, 5.0, 10.0],
                "ball_y": [0.0] * 3,
                "ball_vx": [0.1] * 3,
                "ball_vy": [0.0] * 3,
                "home_1_x": [0.0, 4.0, 9.0],
                "home_1_y": [0.0] * 3,
                "home_1_vx": [0.1] * 3,
                "home_1_vy": [0.0] * 3,
                "home_2_x": [20.0, 25.0, 30.0],
                "home_2_y": [10.0] * 3,
                "home_2_vx": [2.0] * 3,
                "home_2_vy": [0.0] * 3,
                "away_1_x": [35.0] * 3,
                "away_1_y": [0.0] * 3,
                "away_1_vx": [0.0] * 3,
                "away_1_vy": [0.0] * 3,
                "player_possession": ["home_1"] * 3,
            },
            index=index,
        )

    def test_dangerous_accessible_space_second_call(self):
        td = self._get_td_das(index=[0, 1, 2])
        columns = td.columns.to_list() + ["dangerous_accessible_space"]

        td.add_dangerous_accessible_space(mask=td["frame"] == 10)
        self.assertListEqual(td.columns.to_list(), columns)
        das = td["dangerous_accessible_space"]
        self.assertListEqual(das.notna().to_list(), [True, False, False])

        td.add_dangerous_accessible_space(mask=td["frame"] > 10)
        self.assertListEqual(td.columns.to_list(), columns)
        das = td["dangerous_accessible_space"].copy()
        self.assertListEqual(das.notna().to_list(), [False, True, True])

        # a failing call leaves the tracking data as it was
        with self.assertRaises(TypeError):
            td.add_dangerous_accessible_space(not_an_argument=1)
        self.assertListEqual(td.columns.to_list(), columns)
        assert_series_equal(td["dangerous_accessible_space"], das)

    def test_dangerous_accessible_space_index(self):
        td = self._get_td_das(index=[0, 1, 2])
        td.add_dangerous_accessible_space()
        expected = td["dangerous_accessible_space"].to_numpy()
        self.assertEqual(len(np.unique(expected)), 3)

        # index labels that overlap with, but are not equal to, 0..n-1
        td = self._get_td_das(index=[2, 3, 4])
        td.add_dangerous_accessible_space()
        self.assertListEqual(td.index.to_list(), [2, 3, 4])
        np.testing.assert_allclose(td["dangerous_accessible_space"], expected)


class TestTrackingDataNonDefaultIndex(unittest.TestCase):
    """Every method should give the same result on a slice of a game, whose index
    does not start at 0 (e.g. `td[td["period_id"] == 2]`), as on the same slice with
    a reset index. Pandas aligns on index labels without an error, so mixing up row
    positions and index labels only shows up with a non-default index."""

    @classmethod
    def setUpClass(cls):
        game = get_saved_game("synced_game", path=os.path.join("docs", "saved_games"))
        cls.offset = 4000
        cls.sliced = game.tracking_data.iloc[cls.offset : cls.offset + 600].copy()
        # needed for the dangerous accessible space
        reset = cls.sliced.reset_index(drop=True)
        reset.add_individual_player_possession()
        cls.sliced["player_possession"] = reset["player_possession"].to_numpy()
        cls.event_data = game.event_data
        cls.home_team_id = game.home_team_id
        cls.pitch_dimensions = game.pitch_dimensions
        cls.column_ids = game.get_column_ids()[:3] + ["ball"]

    def _assert_same_added_columns(self, method, **kwargs):
        sliced = self.sliced.copy()
        reset = self.sliced.reset_index(drop=True)
        getattr(sliced, method)(**kwargs)
        getattr(reset, method)(**kwargs)
        self.assertListEqual(sliced.index.to_list(), self.sliced.index.to_list())
        assert_frame_equal(sliced.reset_index(drop=True), reset)

    def _assert_same_output(self, method, label_kwargs=(), **kwargs):
        """label_kwargs: names of the kwargs that are index labels"""
        reset = self.sliced.reset_index(drop=True)
        sliced_kwargs = {
            key: value + self.offset if key in label_kwargs else value
            for key, value in kwargs.items()
        }
        sliced_output = getattr(self.sliced, method)(**sliced_kwargs)
        reset_output = getattr(reset, method)(**kwargs)
        if isinstance(sliced_output, tuple):
            for sliced_part, reset_part in zip(sliced_output, reset_output):
                np.testing.assert_array_equal(sliced_part, reset_part)
        elif isinstance(sliced_output, pd.DataFrame):
            assert_frame_equal(sliced_output, reset_output)
        else:
            np.testing.assert_allclose(sliced_output, reset_output)

    def test_methods_that_add_columns(self):
        cases = {
            "add_velocity": {"column_ids": self.column_ids, "allow_overwrite": True},
            "add_acceleration": {
                "column_ids": self.column_ids,
                "allow_overwrite": True,
            },
            "filter_tracking_data": {"column_ids": self.column_ids},
            "add_individual_player_possession": {},
            "add_team_possession": {
                "event_data": self.event_data,
                "home_team_id": self.home_team_id,
                "allow_overwrite": True,
            },
            "add_dangerous_accessible_space": {"mask": self.sliced["frame"] % 100 == 0},
        }
        for method, kwargs in cases.items():
            with self.subTest(method=method):
                if method == "add_dangerous_accessible_space":
                    if importlib.util.find_spec("accessible_space") is None:
                        self.skipTest("accessible_space is not installed")
                    # the mask is a Series on the index of the slice
                    sliced = self.sliced.copy()
                    reset = self.sliced.reset_index(drop=True)
                    sliced.add_dangerous_accessible_space(mask=kwargs["mask"])
                    reset.add_dangerous_accessible_space(
                        mask=kwargs["mask"].reset_index(drop=True)
                    )
                    assert_frame_equal(sliced.reset_index(drop=True), reset)
                    continue
                self._assert_same_added_columns(method, **kwargs)

    def test_methods_that_return_values(self):
        cases = {
            "get_covered_distance": (
                {
                    "column_ids": self.column_ids[:2],
                    "velocity_intervals": (3, 8),
                    "acceleration_intervals": (-1, 1),
                    "start_idx": 100,
                    "end_idx": 400,
                },
                ("start_idx", "end_idx"),
            ),
            "get_pressure_on_player": (
                {
                    "index": 100,
                    "column_id": self.column_ids[0],
                    "pitch_size": self.pitch_dimensions,
                },
                ("index",),
            ),
            "get_pitch_control": (
                {
                    "pitch_dimensions": self.pitch_dimensions,
                    "n_x_bins": 21,
                    "n_y_bins": 14,
                    "start_idx": 100,
                    "end_idx": 102,
                },
                ("start_idx", "end_idx"),
            ),
            "get_approximate_voronoi": (
                {
                    "pitch_dimensions": self.pitch_dimensions,
                    "n_x_bins": 21,
                    "n_y_bins": 14,
                    "start_idx": 100,
                    "end_idx": 102,
                },
                ("start_idx", "end_idx"),
            ),
        }
        for method, (kwargs, label_kwargs) in cases.items():
            with self.subTest(method=method):
                self._assert_same_output(method, label_kwargs, **kwargs)
