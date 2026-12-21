import os
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from databallpy.utils.errors import DataBallPyError
from databallpy.utils.get_game import get_game
from databallpy.visualize import (
    _get_events_mask,
    _get_overlay_pitch_color,
    _plot_player_positions,
    _pre_check_plot_td_inputs,
    diff_frames,
    plot_events,
    plot_soccer_pitch,
    plot_tracking_data,
    requires_ffmpeg,
    save_tracking_video,
)


class TestVisualize(unittest.TestCase):
    def setUp(self):
        self.game = get_game(
            tracking_data_loc="tests/test_data/tracab_td_test.dat",
            tracking_metadata_loc="tests/test_data/tracab_metadata_test.xml",
            tracking_data_provider="tracab",
            event_data_loc="tests/test_data/f24_test.xml",
            event_metadata_loc="tests/test_data/f7_test.xml",
            event_data_provider="opta",
            check_quality=False,
        )
        self.game.tracking_data["player_possession"] = "home_34"

    def test_get_overlay_pitch_color(self):
        assert _get_overlay_pitch_color("viridis") == plt.get_cmap("viridis")(0)

        # visible through the transparent middle of the colormap
        cmap = LinearSegmentedColormap.from_list(
            "test", [(0, 1, 0, 1), (0.5, 0.5, 0, 0), (1, 0, 0, 1)]
        )
        assert _get_overlay_pitch_color(cmap) == "white"

    def test_requires_ffmpeg_wrapper(self):
        @requires_ffmpeg
        def test_function():
            return "Hello World"

        self.assertEqual(test_function(), "Hello World")

    def test_plot_soccer_pitch(self):
        pitch, ax = plot_soccer_pitch()
        self.assertIsInstance(pitch, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.lines), 27)
        self.assertEqual(len(ax.collections), 3)

        pitch, ax = plot_soccer_pitch(pitch_color="white")
        self.assertIsInstance(pitch, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.lines), 27)
        self.assertEqual(len(ax.collections), 3)

        with self.assertRaises(ValueError):
            plot_soccer_pitch(pitch_color="invalid_color")

    def test_plot_events(self):
        game = self.game.copy()

        # Call plot_events function with different arguments
        fig, ax = plot_events(
            game,
            events=["pass", "dribble"],
            player_ids=[45849],
            team_id=3,
            color_by_col="team_id",
            team_colors=["blue", "red"],
            title="My Test Plot",
        )
        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)

        # Check plot elements
        self.assertEqual(ax.get_title(), "My Test Plot")
        self.assertEqual(ax.get_legend().get_texts()[0].get_text(), "TeamOne")
        self.assertEqual(ax.get_legend().get_texts()[1].get_text(), "TeamTwo")
        self.assertEqual(len(ax.collections), 5)

        fig, ax = plot_events(
            game,
            events=["pass", "dribble"],
            player_ids=[45849],
            outcome=1,
            team_id=3,
            color_by_col="team_id",
            team_colors=["blue", "red"],
            title="My Test Plot",
        )
        assert fig is None
        assert ax is None

        fig, ax = plot_events(
            game,
            events=["pass", "dribble"],
            player_ids=[45849],
            team_id=3,
            color_by_col="databallpy_event",
            team_colors=["blue", "red"],
            title="My Test Plot2",
        )
        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)

        # Check plot elements
        self.assertEqual(ax.get_title(), "My Test Plot2")
        self.assertEqual(ax.get_legend().get_texts()[0].get_text(), "dribble")
        self.assertEqual(len(ax.collections), 4)

        fig, ax = plot_events(
            game,
            events=["pass", "dribble"],
            player_ids=[45849],
            team_id=3,
            team_colors=["blue", "red"],
            title="My Test Plot3",
        )
        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)

        # Check plot elements
        self.assertEqual(ax.get_title(), "My Test Plot3")
        self.assertEqual(len(ax.collections), 4)

    def test_get_events_mask(self):
        event_data = pd.DataFrame(
            {
                "action_type": ["pass", "cross", "clearance", "foul", None],
                "action_result": ["success", "fail", "success", "fail", None],
            }
        )
        np.testing.assert_array_equal(
            _get_events_mask(event_data, ["pass"]).values,
            [True, True, False, False, False],
        )
        np.testing.assert_array_equal(
            _get_events_mask(event_data, ["cross", "clearance"]).values,
            [False, True, True, False, False],
        )

    def test_plot_events_action_types(self):
        game = self.game.copy()
        action_types = game.event_data["action_type"].dropna().unique().tolist()
        fig, ax = plot_events(game, events=action_types)
        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)

    def test_plot_events_wrong_input(self):
        with self.assertRaises(TypeError):
            plot_events(self.game.copy(), events="passes")
        with self.assertRaises(ValueError):
            plot_events(self.game.copy(), events=["wrong_event"])
        with self.assertRaises(ValueError):
            plot_events(self.game.copy(), outcome="false")
        with self.assertRaises(ValueError):
            plot_events(self.game.copy(), player_ids=[1, 2])
        with self.assertRaises(ValueError):
            plot_events(self.game.copy(), team_id="12345678")

    def test_plot_tracking_data(self):
        game = self.game.copy()
        idx = 1
        x, _ = np.meshgrid(np.linspace(0, 10, 10), np.linspace(0, 10, 10))
        with self.assertRaises(DataBallPyError):
            fig, ax = plot_tracking_data(
                game,
                idx,
                title="My Test Plot",
                heatmap_overlay=x,
                overlay_cmap="viridis",
                add_velocities=True,
            )

        game.tracking_data.add_velocity(["home_34", "away_17", "ball"])
        game.tracking_data["databallpy_event"] = "pass"
        game.tracking_data["event_id"] = game.pass_events["event_id"].iloc[0]
        game._is_synchronised = True

        fig, ax = plot_tracking_data(
            game,
            idx,
            title="My Test Plot",
            add_player_possession=True,
            add_velocities=True,
            heatmap_overlay=x,
            overlay_cmap="viridis",
            events=["pass", "dribble"],
            variable_of_interest="12",
        )
        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)

        plt.close(fig)

    def test_save_game_clip(self):
        game = self.game.copy()
        game.home_players = game.home_players.iloc[0:1]
        game.home_players["shirt_num"] = 34
        game.away_players = game.away_players.iloc[0:1]
        game.away_players["shirt_num"] = 17
        game.tracking_data["player_possession"] = [
            None,
            "home_34",
            None,
            None,
            "away_17",
        ]
        series = pd.Series([22, 23, 25], index=[1, 2, 3])
        with self.assertRaises(DataBallPyError):
            save_tracking_video(
                game,
                1,
                3,
                save_folder="tests/test_data",
                title="test_clip",
                events=["pass"],
            )
        with self.assertRaises(DataBallPyError):
            save_tracking_video(
                game,
                0,
                2,
                save_folder="tests/test_data",
                title="test_clip",
                variable_of_interest=series,
            )
        with self.assertRaises(DataBallPyError):
            save_tracking_video(
                game,
                1,
                3,
                save_folder="tests/test_data",
                title="test_clip",
                heatmap_overlay=np.zeros((4, 10, 10)),
            )
        with self.assertRaises(DataBallPyError):
            save_tracking_video(
                game,
                1,
                3,
                save_folder="tests/test_data",
                title="test_clip",
                heatmap_overlay=np.zeros((3, 10, 10, 10)),
            )

        with self.assertRaises(DataBallPyError):
            save_tracking_video(
                game,
                1,
                3,
                save_folder="tests/test_data",
                title="test_clip",
                heatmap_overlay=np.zeros((3, 10, 10)),
                overlay_cmap="custom_cmap",
            )

        if os.path.exists("tests/test_data/test_clip.mp4"):
            os.remove("tests/test_data/test_clip.mp4")

        game.tracking_data["databallpy_event"] = None
        game.tracking_data["event_id"] = None
        game.tracking_data.loc[2, "databallpy_event"] = "pass"
        game.tracking_data.loc[2, "event_id"] = game.pass_events["event_id"].iloc[0]
        game._is_synchronised = True

        heatmap = np.zeros((3, 10, 10))

        # make plotting event player name very long for long string handling
        game.event_data.loc[3, "player_name"] *= 4
        save_tracking_video(
            game,
            1,
            3,
            save_folder="tests/test_data",
            title="test_clip",
            add_player_possession=True,
            variable_of_interest=series,
            heatmap_overlay=heatmap,
            overlay_cmap="viridis",
            events=["pass"],
        )

        assert os.path.exists("tests/test_data/test_clip.mp4")
        os.remove("tests/test_data/test_clip.mp4")

    def test_save_game_clip_with_events(self):
        synced_game = get_game(
            tracking_data_loc="tests/test_data/sync/tracab_td_sync_test.dat",
            tracking_metadata_loc="tests/test_data/sync/tracab_metadata_sync_test.xml",
            tracking_data_provider="tracab",
            event_data_loc="tests/test_data/sync/opta_events_sync_test.xml",
            event_metadata_loc="tests/test_data/sync/opta_metadata_sync_test.xml",
            event_data_provider="opta",
            check_quality=False,
        )
        synced_game.home_players = synced_game.home_players.iloc[1:2]
        synced_game.away_players = synced_game.away_players.iloc[0:1]
        for col in synced_game.get_column_ids():
            mask = synced_game.tracking_data[col + "_x"].notnull()
            synced_game.tracking_data.loc[mask, col + "_vx"] = 2
            synced_game.tracking_data.loc[mask, col + "_vy"] = 2
            synced_game.tracking_data.loc[mask, col + "_velocity"] = 2.67
        synced_game.allow_synchronise_tracking_and_event_data = True

        synced_game.synchronise_tracking_and_event_data(n_batches=2)
        events = [
            "pass",
            "dribble",
            "shot",
        ]

        if os.path.exists("tests/test_data/test_game_with_events.mp4"):
            os.remove("tests/test_data/test_game_with_events.mp4")

        save_tracking_video(
            synced_game,
            1,
            10,
            save_folder="tests/test_data",
            title="test_game_with_events",
            events=events,
            heatmap_overlay=np.zeros((10, 10, 10)),
            add_velocities=True,
            verbose=False,
        )

        assert os.path.exists("tests/test_data/test_game_with_events.mp4")
        os.remove("tests/test_data/test_game_with_events.mp4")

    def test_plot_player_positions(self):
        game = self.game
        idx = 1
        td = game.tracking_data.loc[[idx]]
        home_cols = np.array(
            [[x + "_x", x + "_y"] for x in game.get_column_ids(team="home")]
        ).reshape(1, -1)[0]
        away_cols = np.array(
            [[x + "_x", x + "_y"] for x in game.get_column_ids(team="away")]
        ).reshape(1, -1)[0]
        td_ht = td[home_cols]
        td_at = td[away_cols]

        _, ax = plot_soccer_pitch(field_dimen=game.pitch_dimensions)
        n_pitch_collections = len(ax.collections)

        variable_fig_objs, ax = _plot_player_positions(
            ax, td_ht, td_at, idx, ["green", "red"], [], alpha=0.8
        )

        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(len(ax.collections), n_pitch_collections + 2)

        n_labels = sum(
            td_ht.loc[idx][[c for c in home_cols if c.endswith("_x")]].notna()
        ) + sum(td_at.loc[idx][[c for c in away_cols if c.endswith("_x")]].notna())
        self.assertEqual(len(variable_fig_objs), 2 + n_labels)
        for scatter in variable_fig_objs[:2]:
            self.assertAlmostEqual(scatter.get_alpha(), 0.8)
        plt.close(ax.figure)

    def test_diff_frames(self):
        game = self.game
        frame_1_idx = 1
        frame_2_idx = 2
        td_2 = game.tracking_data.copy()

        fig, ax = diff_frames(
            game,
            frame_1_idx,
            td_2,
            frame_2_idx,
            title="Diff frames test",
        )

        self.assertIsInstance(fig, plt.Figure)
        self.assertIsInstance(ax, plt.Axes)
        self.assertEqual(ax.get_title(), "Diff frames test")
        self.assertGreaterEqual(len(ax.collections), 8)

        overlay_collections = ax.collections[3:]
        self.assertAlmostEqual(overlay_collections[0].get_alpha(), 0.9)
        self.assertAlmostEqual(overlay_collections[1].get_alpha(), 0.9)
        self.assertAlmostEqual(overlay_collections[3].get_alpha(), 0.5)
        self.assertAlmostEqual(overlay_collections[4].get_alpha(), 0.5)

        plt.close(fig)

    def test_pre_check_plot_td_inputs(self):
        game = self.game.copy()
        _pre_check_plot_td_inputs(
            game, game.tracking_data, [], None, False, False, None, "viridis"
        )

        with self.assertRaises(DataBallPyError):
            _pre_check_plot_td_inputs(
                "game", game.tracking_data, [], None, False, False, None, "viridis"
            )

        with self.assertRaises(DataBallPyError):
            _pre_check_plot_td_inputs(
                game,
                game.tracking_data,
                [],
                [1] * (len(game.tracking_data) + 2),
                False,
                False,
                None,
                "viridis",
            )

        game.tracking_data.drop(columns=["player_possession"], inplace=True)
        with self.assertRaises(DataBallPyError):
            _pre_check_plot_td_inputs(
                game, game.tracking_data, [], None, True, False, None, "viridis"
            )

        with self.assertRaises(DataBallPyError):
            _pre_check_plot_td_inputs(
                game, game.tracking_data, [], None, False, True, None, "viridis"
            )

        with self.assertRaises(DataBallPyError):
            _pre_check_plot_td_inputs(
                game,
                game.tracking_data,
                [],
                None,
                False,
                False,
                [[2, 3, 4], [5, 6, 7]],
                "viridis",
            )
        with self.assertRaises(DataBallPyError):
            _pre_check_plot_td_inputs(
                game,
                game.tracking_data.iloc[0:1],
                [],
                None,
                False,
                False,
                np.array([[[2, 3, 4], [5, 6, 7]], [[2, 3, 4], [5, 6, 7]]]),
                "viridis",
            )

        with self.assertRaises(DataBallPyError):
            _pre_check_plot_td_inputs(
                game,
                game.tracking_data,
                [],
                None,
                False,
                False,
                [[2, 3, 4], [5, 6, 7]],
                "my_custom_cmap",
            )
