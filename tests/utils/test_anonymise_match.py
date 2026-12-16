import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from databallpy import get_game
from databallpy.schemas import FreezeFrameData, TrackingData
from databallpy.utils.anonymise_game import (
    add_new_pseudonym,
    anonymise_datetime,
    anonymise_game,
    anonymise_players,
    anonymise_teams,
    get_player_mappings,
    get_team_mappings,
    rename_tracking_data_columns,
)
from databallpy.utils.errors import DataBallPyError
from databallpy.utils.utils import MISSING_INT
from tests.pandas_testing import assert_frame_equal


def _assert_event_type_datetimes(game):
    """The event type dataframes take the datetime of the anonymised event data."""
    ed_datetime = game.event_data.set_index("event_id")["datetime"]
    for df in [game.pass_events, game.dribble_events, game.shot_events]:
        assert len(df) > 0
        expected = ed_datetime.loc[df["event_id"]].reset_index(drop=True)
        assert (df["datetime"].reset_index(drop=True) == expected).all()


class TestAnonymiseGame(unittest.TestCase):
    def setUp(self):
        self.keys = pd.DataFrame(
            {
                "name": ["real player 1", "real player 2", "real team 1"],
                "pseudonym": ["P-64b32c78", "P-24f9904f", "T-b4ac4483"],
                "salt": ["20e4b3623451260d", "59b74fe77af66edc", "a90a819f61813012"],
                "original_id": [111, 3256, "T222"],
            }
        )
        self.game = get_game(
            tracking_data_loc="tests/test_data/tracab_td_test.dat",
            tracking_metadata_loc="tests/test_data/tracab_metadata_test.xml",
            event_data_loc="tests/test_data/f24_test.xml",
            event_metadata_loc="tests/test_data/f7_test.xml",
            tracking_data_provider="tracab",
            event_data_provider="opta",
            check_quality=False,
        )
        self.game.home_players.loc[
            self.game.home_players["full_name"] == "Jan Boskamp", "shirt_num"
        ] = 34
        self.game.away_players.loc[
            self.game.away_players["full_name"] == "Pepijn Blok", "shirt_num"
        ] = 17
        tracking_data = self.game.tracking_data.copy()
        tracking_data["home_1_x"] = [0, 0, 0, 0, 0]
        tracking_data["home_1_y"] = [0, 0, 0, 0, 0]
        tracking_data["away_2_x"] = [10, 10, 10, 10, 10]
        tracking_data["away_2_y"] = [10, 10, 12, 120, 12]
        tracking_data = TrackingData(tracking_data)
        self.game.tracking_data = tracking_data.copy()

    @patch("databallpy.utils.anonymise_game.anonymise_players")
    @patch("databallpy.utils.anonymise_game.anonymise_teams")
    @patch("databallpy.utils.anonymise_game.anonymise_datetime")
    def test_anonymise_game(self, mock_an_dt, mock_an_teams, mock_an_players):
        mock_an_teams.return_value = ("an_teams_game", "an_teams_keys")
        mock_an_players.return_value = ("an_players_game", "an_players_keys")
        mock_an_dt.return_value = "an_datetimes_game"

        res_game, res_keys = anonymise_game(
            self.game.copy(),
            self.keys.copy(),
            pd.to_datetime("2020-1-1 13:00:00", utc=True),
        )
        assert res_game == "an_datetimes_game"
        assert res_keys == "an_teams_keys"

        called_args_players = mock_an_players.call_args_list[0][0]
        assert len(mock_an_players.call_args_list) == 1
        assert len(called_args_players) == 2
        assert called_args_players[0] == self.game.copy()
        assert_frame_equal(called_args_players[1], self.keys)

        called_args_teams = mock_an_teams.call_args_list[0][0]
        assert len(mock_an_teams.call_args_list) == 1
        assert len(called_args_teams) == 2
        assert called_args_teams[0] == "an_players_game"
        assert called_args_teams[1] == "an_players_keys"

        called_args_dt = mock_an_dt.call_args_list[0][0]
        assert len(mock_an_dt.call_args_list) == 1
        assert len(called_args_dt) == 2
        assert called_args_dt[0] == "an_teams_game"
        assert called_args_dt[1] == pd.to_datetime("2020-1-1 13:00:00", utc=True)

    def test_anonymise_game_errors(self):
        with self.assertRaises(DataBallPyError):
            anonymise_game(self.game.copy(), self.keys.copy().drop(columns="salt"))

        with self.assertRaises(DataBallPyError):
            keys = self.keys.copy()
            keys["new_col"] = 1
            anonymise_game(self.game.copy(), keys)

        with self.assertRaises(ValueError):
            anonymise_game(
                self.game.copy(), self.keys.copy(), pd.to_datetime("2020-1-1 13:00:00")
            )

    def test_add_new_pseudonym_wrong_key(self):
        with self.assertRaises(ValueError):
            add_new_pseudonym(
                self.keys.copy(), key_type="competition", name="team2", old_id="t123"
            )

    def test_add_new_pseudonym_not_a_new_id(self):
        keys = add_new_pseudonym(
            self.keys.copy(), key_type="team", name="real team 1", old_id="T222"
        )
        assert_frame_equal(keys, self.keys)

    def test_add_new_pseudonym_new_player(self):
        res_keys = add_new_pseudonym(
            self.keys.copy(), key_type="player", name="real player 3", old_id=456
        )
        # can not know the pseudonym since the salt is randomly generated
        assert len(res_keys) == 4
        assert res_keys.isnull().sum().sum() == 0
        assert "real player 3" in res_keys["name"].values
        assert (
            res_keys.loc[res_keys["name"] == "real player 3", "original_id"].iloc[0]
            == 456
        )

    def test_get_player_mappings(self):
        home_players = pd.DataFrame(
            {
                "full_name": ["real player 1", "real player 3"],
                "id": [111, 333],
                "shirt_num": [12, 22],
            }
        )

        away_players = pd.DataFrame(
            {
                "full_name": ["real player 2", "real player 4"],
                "id": [3256, 6543],
                "shirt_num": [4, 12],
            }
        )

        (
            res_player_id_map,
            res_player_name_map,
            res_home_players_jersey_map,
            res_away_players_jersey_map,
            res_keys,
        ) = get_player_mappings(home_players, away_players, self.keys.copy())

        exp_player_id_map = {
            111: "P-64b32c78",
            333: "Unknown",
            3256: "P-24f9904f",
            6543: "Unkown",
        }
        exp_player_name_map = {
            "real player 1": "home_1",
            "real player 3": "home_2",
            "real player 2": "away_1",
            "real player 4": "away_2",
        }
        exp_home_players_jersey_map = {12: 1, 22: 2}
        exp_away_players_jersey_map = {4: 1, 12: 2}

        assert list(res_player_id_map.keys()) == list(exp_player_id_map.keys())
        assert res_player_id_map[111] == exp_player_id_map[111]
        assert res_player_id_map[3256] == exp_player_id_map[3256]
        assert res_player_name_map == exp_player_name_map
        assert res_home_players_jersey_map == exp_home_players_jersey_map
        assert res_away_players_jersey_map == exp_away_players_jersey_map
        assert len(res_keys) == 5
        assert res_keys.isnull().sum().sum() == 0
        assert len(res_keys["pseudonym"].unique()) == 5
        assert len(res_keys["original_id"].unique()) == 5

    def test_anonymise_players(self):
        input_keys = pd.concat(
            [
                self.keys.copy(),
                pd.DataFrame(
                    {
                        "name": "Jan Boskamp2",
                        "pseudonym": "P-0f693aca",
                        "salt": "506dd90aa126b157",
                        "original_id": 45849,
                    },
                    index=[0],
                ),
            ],
            ignore_index=True,
            sort=True,
        )
        input_game = self.game.copy()
        input_game.event_data["to_player_id"] = [np.nan] * 11 + [45849]
        input_game.event_data["to_player_name"] = [np.nan] * 11 + ["Jan Boskamp"]
        input_game.pass_extras.loc[0, "receiver_player_id"] = 45849

        res_game, res_keys = anonymise_players(input_game, input_keys)

        # test the update of the keys df
        assert "Jan Boskamp" not in res_keys["name"].values
        assert len(res_keys) == 7
        assert res_keys.isnull().sum().sum() == 0
        assert len(res_keys["pseudonym"].unique()) == 7
        assert len(res_keys["original_id"].unique()) == 7
        assert res_keys["pseudonym"].str.startswith("P-").sum() == 6

        # test the changes in the game event data
        # events without a player (MISSING_INT) are not mapped to a pseudonym
        player_ids = res_game.event_data["player_id"].dropna()
        assert len(player_ids) == 9
        assert player_ids.str.startswith("P-").all()
        name_mask = (
            res_game.event_data["player_name"].str.startswith("home")
            | res_game.event_data["player_name"].str.startswith("away")
            | res_game.event_data["player_name"].isnull()
        )
        assert name_mask.all()
        assert res_game.event_data.iloc[5]["player_id"] == "P-0f693aca"
        assert res_game.event_data.iloc[7]["player_name"] == "home_2"
        assert res_game.event_data.loc[11, "to_player_id"] == "P-0f693aca"
        assert res_game.event_data.loc[11, "to_player_name"] == "home_2"

        # test changes in the extras, the event type dataframes are joined with
        # the anonymised event data
        assert res_game.pass_extras.loc[0, "receiver_player_id"] == "P-0f693aca"
        for df in [res_game.pass_events, res_game.dribble_events, res_game.shot_events]:
            assert len(df) > 0
            assert df["player_id"].str.startswith("P-").all()

        # test changes in tracking data column names
        for col in ["home_34_x", "away_17_y"]:
            assert col not in res_game.tracking_data.columns

    def test_rename_tracking_data_columns(self):
        jersey_map = {34: 1, 1: 2}
        res_td = rename_tracking_data_columns(
            self.game.tracking_data.copy(), jersey_map, "home"
        )
        for exp_col in ["home_1_x", "home_1_y", "home_2_x", "home_2_y"]:
            assert exp_col in res_td.columns

        np.testing.assert_allclose(
            res_td["home_1_x"].values, self.game.tracking_data["home_34_x"].values
        )
        np.testing.assert_allclose(
            res_td["home_2_y"].values, self.game.tracking_data["home_1_y"].values
        )

    def test_rename_tracking_data_columns_freeze_frames(self):
        freeze_frame_data = FreezeFrameData(
            {
                "ball_x": [1.0],
                "home_34_x": [2.0],
                "home_34_y": [3.0],
                "home_u1_x": [4.0],
                "home_u1_y": [5.0],
            },
            index=pd.Index([0], name="event_id"),
        )
        res = rename_tracking_data_columns(freeze_frame_data, {34: 1}, "home")
        self.assertListEqual(
            res.columns.to_list(),
            ["ball_x", "home_1_x", "home_1_y", "home_u1_x", "home_u1_y"],
        )
        self.assertIsInstance(res, FreezeFrameData)

    def test_anonymise_players_freeze_frames(self):
        input_game = self.game.copy()
        input_game.freeze_frame_data = FreezeFrameData(
            {"home_34_x": [2.0], "home_34_y": [3.0], "away_u1_x": [4.0]},
            index=pd.Index([0], name="event_id"),
        )
        idx = input_game.home_players.index[input_game.home_players["shirt_num"] == 34]
        res_game, _ = anonymise_players(input_game, self.keys.copy())
        new_jersey = res_game.home_players.loc[idx[0], "shirt_num"]
        self.assertNotEqual(new_jersey, 34)
        self.assertListEqual(
            res_game.freeze_frame_data.columns.to_list(),
            [f"home_{new_jersey}_x", f"home_{new_jersey}_y", "away_u1_x"],
        )

    def test_rename_tracking_data_columns_error(self):
        jersey_map = {35: 1, 1: 2}
        with self.assertRaises(ValueError):
            rename_tracking_data_columns(
                self.game.tracking_data.copy(), jersey_map, "home"
            )

    def test_get_team_mappings(self):
        (res_team_map_id, res_team_name_map, res_keys) = get_team_mappings(
            "real team 1", "new team 2", "T222", 12314, self.keys.copy()
        )

        assert list(res_team_map_id.keys()) == ["T222", 12314]
        assert res_team_map_id["T222"] == "T-b4ac4483"
        assert list(res_team_name_map.keys()) == ["real team 1", "new team 2"]
        assert res_team_name_map["real team 1"] == "T-b4ac4483"
        assert len(res_keys) == 4
        assert res_keys.loc[3, "pseudonym"][:2] == "T-"
        assert res_keys.loc[3, "original_id"] == 12314
        assert res_keys.loc[3, "name"] == "new team 2"

    def test_anonymise_teams(self):
        input_game = self.game.copy()
        res_game, res_keys = anonymise_teams(input_game.copy(), self.keys.copy())

        for val in [
            res_game.home_team_id,
            res_game.away_team_id,
            res_game.home_team_id,
            res_game.away_team_id,
        ]:
            assert val[:2] == "T-"

        assert res_game.home_team_id == res_game.home_team_name
        assert res_game.away_team_id == res_game.away_team_name

        team_ids = [res_game.home_team_id, res_game.away_team_id]
        for df in [res_game.pass_events, res_game.dribble_events, res_game.shot_events]:
            assert len(df) > 0
            assert df["team_id"].isin(team_ids).all()

        assert len(res_keys) == 5

    def test_anonymise_datetime(self):
        input_game = self.game.copy()
        input_game.event_data["tracking_frame"] = [MISSING_INT] * 11 + [1509996]
        input_game._is_synchronised = True
        dt_diff = (
            input_game.tracking_data["datetime"].iloc[0]
            - input_game.event_data["datetime"].iloc[0]
        )
        input_game.event_data["datetime"] += dt_diff + pd.to_timedelta(5, unit="seconds")
        ed_dt_diff = (
            input_game.event_data["datetime"].iloc[0]
            - input_game.periods["start_datetime_ed"].iloc[0]
        )
        input_game.periods["start_datetime_ed"] += ed_dt_diff
        input_game.periods["end_datetime_ed"] += ed_dt_diff

        base_time = pd.to_datetime("2020-10-10 12:00:00.000", utc=True)
        res_game = anonymise_datetime(input_game.copy(), base_time=base_time)

        assert res_game.tracking_data["datetime"].iloc[0] == base_time
        assert (
            res_game.tracking_data["datetime"].iloc[0]
            - res_game.tracking_data["datetime"].iloc[-1]
        ) == (
            input_game.tracking_data["datetime"].iloc[0]
            - input_game.tracking_data["datetime"].iloc[-1]
        )
        assert res_game.periods["start_datetime_td"].iloc[0] == base_time
        np.testing.assert_almost_equal(
            res_game.tracking_data["frame"],
            np.arange(len(res_game.tracking_data)) + 1,
        )
        assert res_game.periods["start_frame"].iloc[0] == 1

        np.testing.assert_almost_equal(
            res_game.away_players["start_frame"].values, [1, 1]
        )
        np.testing.assert_almost_equal(res_game.home_players["end_frame"].values, [5, 3])

        assert res_game.event_data["datetime"].iloc[0] == base_time + pd.to_timedelta(
            5, unit="seconds"
        )
        assert (
            res_game.event_data["datetime"].iloc[0]
            - res_game.event_data["datetime"].iloc[-1]
        ) == (
            input_game.event_data["datetime"].iloc[0]
            - input_game.event_data["datetime"].iloc[-1]
        )
        assert res_game.event_data.loc[11, "tracking_frame"] == 4
        assert res_game.periods["start_datetime_ed"].iloc[
            0
        ] == base_time + pd.to_timedelta(5, unit="seconds")

        _assert_event_type_datetimes(res_game)

    def test_anonymise_datetime_no_tracking_data(self):
        input_game = self.game.copy()
        input_game._is_synchronised = False
        input_game.tracking_data = TrackingData()
        input_game.periods.drop(
            columns=[
                "start_frame",
                "end_frame",
                "start_datetime_td",
                "end_datetime_td",
            ],
            inplace=True,
        )
        input_game.home_players.loc[:, ["start_frame", "end_frame"]] = MISSING_INT
        input_game.away_players.loc[:, ["start_frame", "end_frame"]] = MISSING_INT

        input_game.periods.loc[0, "start_datetime_ed"] = input_game.event_data[
            "datetime"
        ].iloc[0] - pd.Timedelta(15, unit="seconds")

        base_time = pd.to_datetime("2020-10-11 12:00:00.000", utc=True)
        res_game = anonymise_datetime(input_game.copy(), base_time=base_time)

        assert res_game.event_data["datetime"].iloc[0] == base_time
        assert (
            res_game.event_data["datetime"].iloc[0]
            - res_game.event_data["datetime"].iloc[-1]
        ) == (
            input_game.event_data["datetime"].iloc[0]
            - input_game.event_data["datetime"].iloc[-1]
        )
        assert res_game.periods["start_datetime_ed"].iloc[0] == base_time - pd.Timedelta(
            15, unit="seconds"
        )

        _assert_event_type_datetimes(res_game)
