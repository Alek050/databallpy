import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from databallpy import get_game
from databallpy.data_parsers.event_data_parsers import load_wyscout_event_data
from databallpy.data_parsers.event_data_parsers.wyscout_parser import (
    _check_input_values,
    _fix_text,
    _fix_v3_locations,
    _get_formation,
    _get_players,
    _get_v2_action_type,
    _get_v2_result,
    _get_v2_rows,
    _get_v3_action,
    _get_v3_location,
    _get_v3_rows,
    _get_v3_seconds,
    _get_version,
    _is_touch_pass,
    _meters_to_wyscout_x,
    _wyscout_to_meters,
)
from databallpy.utils.constants import MISSING_INT
from databallpy.utils.warnings import DataBallPyWarning

V2_EVENTS_LOC = "tests/test_data/wyscout_v2_events_test.json"
V2_MATCH_LOC = "tests/test_data/wyscout_v2_match_test.json"
V3_LOC = "tests/test_data/wyscout_v3_test.json"


def _to_list(column: pd.Series) -> list:
    """The values of a column, with None for missing values (pandas 3 gives nan for
    missing strings)."""
    return [None if pd.isna(value) else value for value in column]


class TestWyscoutParserV2(unittest.TestCase):
    """Made-up Wyscout v2 events (like the open data) with a separate match file,
    without shirt numbers."""

    @classmethod
    def setUpClass(cls):
        with unittest.TestCase().assertWarnsRegex(
            DataBallPyWarning, "made-up shirt numbers"
        ):
            cls.event_data, cls.metadata, cls.extras = load_wyscout_event_data(
                V2_EVENTS_LOC, V2_MATCH_LOC
            )

    def test_metadata(self):
        md = self.metadata
        self.assertEqual(md.game_id, 1001)
        self.assertEqual(md.pitch_dimensions, [105.0, 68.0])
        self.assertTrue(pd.isna(md.frame_rate) or md.frame_rate == MISSING_INT)
        self.assertEqual((md.home_team_id, md.away_team_id), (1, 2))
        self.assertEqual(
            (md.home_team_name, md.away_team_name), ("Home Team", "Away Team")
        )
        # the score after extra time
        self.assertEqual((md.home_score, md.away_score), (2, 1))
        self.assertEqual((md.home_formation, md.away_formation), ("", ""))
        self.assertEqual(md.country, "Test Country")

        expected_home = pd.DataFrame(
            {
                "id": [101, 102, 103, 104],
                "full_name": [
                    "Home Player 1",
                    "Home Player 2",
                    "Home Keeper",
                    "Home Substitute",
                ],
                "formation_place": [MISSING_INT] * 4,
                "position": ["midfielder", "forward", "goalkeeper", "defender"],
                "starter": [True, True, True, False],
                # made-up shirt numbers, counting down from 59
                "shirt_num": [59, 58, 57, 56],
            }
        )
        pd.testing.assert_frame_equal(md.home_players, expected_home)
        self.assertEqual(md.away_players["shirt_num"].tolist(), [59, 58, 57, 56])

        periods = md.periods_frames
        self.assertEqual(periods["period_id"].tolist(), [1, 2, 3, 4, 5])
        # nanoseconds like the event datetimes, also on pandas 3
        for col in ["start_datetime_ed", "end_datetime_ed"]:
            self.assertEqual(periods[col].dt.unit, "ns")
        self.assertEqual(
            periods["start_datetime_ed"].iloc[0],
            pd.Timestamp("2020-01-01 15:00:00", tz="UTC"),
        )
        self.assertEqual(
            periods["start_datetime_ed"].iloc[1],
            pd.Timestamp("2020-01-01 16:00:00", tz="UTC"),
        )
        # the end of a period is the time of its last event
        self.assertEqual(
            periods["end_datetime_ed"].iloc[0],
            pd.Timestamp("2020-01-01 15:01:55", tz="UTC"),
        )
        self.assertTrue(periods["start_datetime_ed"].iloc[2:].isna().all())

    def test_spadl_actions(self):
        ed = self.event_data
        expected_types = [
            "pass",
            "pass",  # touch that ends at an opponent
            "tackle",  # duel with a sliding tackle
            "interception",  # inserted before the pass with the interception
            "pass",
            "take_on",
            "shot",
            None,  # save of a goal
            "pass",
            None,  # offside
            "freekick_short",
            "foul",
            None,  # duel before the ball goes out
            "pass",  # duel before the ball goes out, failed pass
            None,  # ball out
            "corner_crossed",
            "interception",
            "clearance",
            "goalkick",
            "pass",
            "shot",
            "shot_penalty",
            "foul",
            "bad_touch",  # own goal
            None,  # late card foul
            "take_on",  # simulation
            "dribble",  # acceleration
            None,  # fair play
            "shot",
            "keeper_save",
            "pass",
        ]
        self.assertEqual(_to_list(ed["action_type"]), expected_types)
        expected_results = [
            "success",
            "fail",
            "success",
            "success",
            "success",
            "success",
            "success",
            None,
            "offside",
            None,
            "success",
            "yellow_card",
            None,
            "fail",
            None,
            "success",
            "success",
            "fail",
            "success",
            "success",
            "fail",
            "success",
            "yellow_card",  # card of the late card foul
            "owngoal",
            None,
            "fail",
            "success",
            None,
            "fail",
            "success",
            "success",
        ]
        self.assertEqual(_to_list(ed["action_result"]), expected_results)
        bodyparts = ed["action_bodypart"].tolist()
        self.assertEqual(bodyparts[6], "foot_left")
        self.assertEqual(bodyparts[13], "head")
        self.assertEqual(bodyparts[20], "head/other")
        self.assertEqual(bodyparts[21], "foot_right")
        self.assertEqual(bodyparts[29], "other")

        self.assertEqual(
            _to_list(ed["databallpy_event"])[:7],
            ["pass", "pass", "tackle", None, "pass", "dribble", "shot"],
        )
        self.assertEqual(ed["databallpy_event"].iloc[23], "own_goal")
        self.assertEqual(ed["is_successful"].dtype, "boolean")
        self.assertTrue(pd.isna(ed["is_successful"].iloc[3]))
        self.assertFalse(ed["is_successful"].iloc[8])

    def test_columns_and_times(self):
        ed = self.event_data
        self.assertEqual(ed["event_id"].tolist(), list(range(31)))
        for col in ["action_type", "player_name", "team_name", "original_event_id"]:
            self.assertIn(col, ed.columns)
        self.assertEqual(
            ed["original_event_id"].iloc[3], ed["original_event_id"].iloc[4]
        )
        self.assertEqual(ed["original_event"].iloc[3], "interception")
        self.assertEqual(ed["original_event"].iloc[4], "simple pass")
        self.assertEqual(ed["player_name"].iloc[0], "Home Player 1")
        self.assertEqual(ed["team_name"].iloc[2], "Away Team")
        self.assertEqual(ed["player_id"].iloc[14], MISSING_INT)

        self.assertEqual(ed["period_id"].tolist()[-1], 3)
        self.assertEqual(ed["minutes"].iloc[20], 45)
        self.assertAlmostEqual(ed["seconds"].iloc[20], 30.0)
        self.assertEqual(ed["minutes"].iloc[-1], 90)
        self.assertEqual(
            ed["datetime"].iloc[20], pd.Timestamp("2020-01-01 16:00:30", tz="UTC")
        )
        # the start of extra time is unknown
        self.assertTrue(pd.isna(ed["datetime"].iloc[-1]))

    def test_locations(self):
        ed = self.event_data.set_index("event_id")
        np.testing.assert_allclose(
            ed.loc[0, ["start_x", "start_y", "end_x", "end_y"]].astype(float),
            [0.0, 0.0, 10.2991, 6.8029],
            rtol=1e-4,
        )
        # the away team plays from right to left
        np.testing.assert_allclose(
            ed.loc[4, ["start_x", "start_y", "end_x", "end_y"]].astype(float),
            [10.2991, 0.0, -20.2052, -19.5489],
            rtol=1e-4,
        )
        # shots end at the goal zone, blocked shots at their start
        np.testing.assert_allclose(
            ed.loc[6, ["end_x", "end_y"]].astype(float), [-52.5, 0.0]
        )
        np.testing.assert_allclose(
            ed.loc[20, ["start_x", "start_y"]].astype(float),
            ed.loc[20, ["end_x", "end_y"]].astype(float),
        )
        # the failed pass of a duel ends where the ball goes out
        np.testing.assert_allclose(
            ed.loc[13, ["end_x", "end_y"]].astype(float), [47.9167, 26.7158], rtol=1e-4
        )
        # corners start in the corner
        np.testing.assert_allclose(
            ed.loc[15, ["start_x", "start_y"]].astype(float), [-52.5, 34.0]
        )
        # goal kicks start 5 meters in front of the goal
        np.testing.assert_allclose(
            ed.loc[18, ["start_x", "start_y"]].astype(float), [-47.5, 0.0]
        )
        # own goals end in the own goal, of the away team on the right
        np.testing.assert_allclose(
            ed.loc[23, ["end_x", "end_y"]].astype(float), [52.5, 0.0]
        )
        # keeper saves are at the location of the shot
        np.testing.assert_allclose(
            ed.loc[29, ["start_x", "start_y", "end_x", "end_y"]].astype(float),
            [-39.6667, 3.05, -39.6667, 3.05],
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            ed.loc[28, ["start_x", "start_y"]].astype(float), [-39.6667, 3.05], rtol=1e-4
        )

    def test_extras(self):
        shots = self.extras["shot_events"]
        self.assertEqual(shots["event_id"].tolist(), [6, 20, 21, 28])
        self.assertEqual(
            shots["outcome_str"].tolist(),
            ["goal", "blocked", "goal", "miss_on_target"],
        )
        self.assertEqual(
            shots["body_part"].tolist(),
            ["left_foot", "head", "right_foot", "right_foot"],
        )
        self.assertEqual(shots["set_piece"].iloc[2], "penalty")

        passes = self.extras["pass_events"]
        self.assertEqual(
            passes["event_id"].tolist(), [0, 1, 4, 8, 10, 13, 15, 18, 19, 30]
        )
        self.assertEqual(passes["outcome_str"].iloc[3], "offside")
        self.assertEqual(passes["outcome_str"].iloc[1], "unsuccessful")
        self.assertEqual(
            passes.set_index("event_id").loc[[10, 15, 18], "set_piece"].tolist(),
            ["free_kick", "corner_kick", "goal_kick"],
        )

        dribbles = self.extras["dribble_events"]
        self.assertEqual(dribbles["event_id"].tolist(), [5, 25])
        self.assertEqual(dribbles["outcome"].tolist(), [True, False])

    def test_match_file_as_list(self):
        with open(V2_MATCH_LOC) as f:
            match = json.load(f)
        with tempfile.TemporaryDirectory() as directory:
            loc = os.path.join(directory, "match.json")
            with open(loc, "w") as f:
                json.dump([match], f)
            _, metadata, _ = load_wyscout_event_data(V2_EVENTS_LOC, loc)
        self.assertEqual(metadata.game_id, 1001)

    def test_no_teams_and_players(self):
        with open(V2_EVENTS_LOC) as f:
            events = json.load(f)
        events = {"events": events["events"]}
        with open(V2_MATCH_LOC) as f:
            match = json.load(f)
        match["label"] = "Saint-\\u00c9tienne - Away Team, 2 - 1"
        with tempfile.TemporaryDirectory() as directory:
            events_loc = os.path.join(directory, "events.json")
            match_loc = os.path.join(directory, "match.json")
            with open(events_loc, "w") as f:
                json.dump(events, f)
            with open(match_loc, "w") as f:
                json.dump(match, f)
            _, metadata, _ = load_wyscout_event_data(events_loc, match_loc)
        # the team names come from the label of the match
        self.assertEqual(metadata.home_team_name, "Saint-Étienne")
        self.assertEqual(metadata.away_team_name, "Away Team")
        self.assertEqual(metadata.home_players["full_name"].iloc[0], "101")
        self.assertEqual(metadata.home_players["position"].iloc[0], "unspecified")
        self.assertEqual(metadata.country, "")

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "match information"):
            load_wyscout_event_data(V2_EVENTS_LOC)
        with self.assertRaises(TypeError):
            load_wyscout_event_data(1, V2_MATCH_LOC)
        with self.assertRaises(ValueError):
            load_wyscout_event_data(V2_EVENTS_LOC, "match.xml")
        with self.assertRaises(FileNotFoundError):
            load_wyscout_event_data("not_a_file.json", V2_MATCH_LOC)
        with self.assertRaisesRegex(ValueError, "pitch_dimensions"):
            load_wyscout_event_data(V2_EVENTS_LOC, V2_MATCH_LOC, pitch_dimensions=[1])

    def test_pitch_dimensions(self):
        ed, md, _ = load_wyscout_event_data(V3_LOC, pitch_dimensions=(100, 50))
        self.assertEqual(md.pitch_dimensions, [100.0, 50.0])
        np.testing.assert_allclose(
            ed.loc[0, ["start_x", "start_y", "end_x", "end_y"]].astype(float),
            [0.0, 0.0, 10.1753, 6.8029],
            rtol=1e-4,
        )


class TestWyscoutParserV3(unittest.TestCase):
    """Made-up Wyscout v3 events, with the match information and shirt numbers in
    the events file."""

    @classmethod
    def setUpClass(cls):
        cls.event_data, cls.metadata, cls.extras = load_wyscout_event_data(V3_LOC)

    def test_metadata(self):
        md = self.metadata
        self.assertEqual(md.game_id, 1002)
        self.assertEqual((md.home_score, md.away_score), (2, 1))
        self.assertEqual((md.home_formation, md.away_formation), ("433", "442"))
        self.assertEqual(md.home_players["shirt_num"].tolist(), [10, 9, 1, 4])
        self.assertEqual(md.away_players["shirt_num"].tolist(), [3, 8, 11, 1])
        self.assertEqual(
            md.periods_frames["end_datetime_ed"].iloc[1],
            pd.Timestamp("2020-01-01 16:10:00", tz="UTC"),
        )

    def test_spadl_actions(self):
        ed = self.event_data
        expected = [
            ("pass", "success", "foot"),
            ("interception", "success", "foot"),
            ("pass", "success", "foot"),
            ("take_on", "success", "foot"),
            ("shot", "success", "foot_left"),
            (None, None, None),  # conceded goal
            ("dribble", "success", "foot"),  # carry
            ("foul", "yellow_card", "foot"),
            ("freekick_crossed", "fail", "foot"),
            ("pass", "offside", "foot"),
            (None, None, None),  # offside
            ("corner_crossed", "success", "foot"),
            ("goalkick", "success", "foot"),
            ("clearance", "success", "head"),
            ("bad_touch", "owngoal", "other"),
            ("shot_penalty", "success", "foot_right"),
            ("tackle", "success", "foot"),
            ("bad_touch", "fail", "foot"),  # loss
            ("shot", "fail", "head/other"),
            (None, None, None),  # ball out
            ("keeper_save", "success", "other"),
        ]
        actual = list(
            zip(
                _to_list(ed["action_type"]),
                _to_list(ed["action_result"]),
                _to_list(ed["action_bodypart"]),
            )
        )
        self.assertEqual(actual, expected)
        self.assertEqual(ed["original_event"].iloc[1], "interception")
        self.assertEqual(ed["original_event"].iloc[2], "pass")
        self.assertEqual(ed["original_outcome"].iloc[4], "goal")
        self.assertEqual(ed["player_id"].iloc[19], MISSING_INT)

    def test_times(self):
        ed = self.event_data
        self.assertEqual(ed["minutes"].iloc[14], 46)
        self.assertAlmostEqual(ed["seconds"].iloc[14], 0.0)
        self.assertEqual(
            ed["datetime"].iloc[14], pd.Timestamp("2020-01-01 16:01:00", tz="UTC")
        )
        self.assertEqual(
            ed["datetime"].iloc[0], pd.Timestamp("2020-01-01 15:00:01", tz="UTC")
        )

    def test_locations(self):
        ed = self.event_data
        # passes end at their end location
        np.testing.assert_allclose(
            ed.loc[2, ["start_x", "start_y", "end_x", "end_y"]].astype(float),
            [10.2991, 6.8029, -5.1753, 0.0],
            rtol=1e-4,
        )
        # carries end at the end of the carry
        np.testing.assert_allclose(
            ed.loc[6, ["end_x", "end_y"]].astype(float), [10.2991, 0.0], rtol=1e-4
        )
        # shots end at the goal zone, blocked shots at their start
        np.testing.assert_allclose(
            ed.loc[4, ["end_x", "end_y"]].astype(float), [-52.5, -3.05]
        )
        np.testing.assert_allclose(
            ed.loc[18, ["end_x", "end_y"]].astype(float),
            ed.loc[18, ["start_x", "start_y"]].astype(float),
        )
        # actions without an end location end at their start
        np.testing.assert_allclose(
            ed.loc[13, ["end_x", "end_y"]].astype(float), [-41.5, 6.8029], rtol=1e-4
        )
        np.testing.assert_allclose(
            ed.loc[14, ["end_x", "end_y"]].astype(float), [52.5, 0.0]
        )
        np.testing.assert_allclose(
            ed.loc[20, ["start_x", "start_y"]].astype(float), [51.5833, 0.0], rtol=1e-4
        )
        self.assertTrue(np.isnan(ed.loc[19, "end_x"]))

    def test_extras(self):
        passes = self.extras["pass_events"]
        self.assertEqual(passes["event_id"].tolist(), [0, 2, 8, 9, 11, 12])
        self.assertEqual(
            passes["receiver_player_id"].tolist(), [102, 202, MISSING_INT, 102, 202, 101]
        )
        shots = self.extras["shot_events"]
        self.assertEqual(shots["outcome_str"].tolist(), ["goal", "goal", "blocked"])
        self.assertEqual(self.extras["dribble_events"]["event_id"].tolist(), [3])

    def test_get_game(self):
        game = get_game(event_data_loc=V3_LOC, event_data_provider="wyscout")
        self.assertEqual(game.home_team_name, "Home Team")
        self.assertEqual(game.event_data.provider, "wyscout")
        self.assertEqual(len(game.tracking_data), 0)
        self.assertEqual(len(game.shot_events), 3)
        self.assertIn("xg", game.shot_events.columns)
        self.assertGreater(len(game.to_spadl()), 0)

        game_v2 = get_game(
            event_data_loc=V2_EVENTS_LOC,
            event_match_loc=V2_MATCH_LOC,
            event_data_provider="wyscout",
        )
        self.assertEqual(game_v2.away_team_name, "Away Team")
        self.assertEqual(len(game_v2.pass_events), 10)


class TestWyscoutParserHelpers(unittest.TestCase):
    def test_wyscout_to_meters(self):
        # the pitch markings of the Wyscout grid end up at their real distances
        wyscout = np.array(
            [
                [50.0, 50.0],  # centre spot
                [90.0, 50.0],  # penalty spot
                [100.0, 44.0],  # goal post
                [100.0, 56.0],  # goal post
                [94.0, 37.0],  # corner of the six yard box
                [84.0, 19.0],  # corner of the penalty area
                [100.0, 100.0],  # corner of the pitch
                [102.0, -1.0],  # outside the pitch, scaled linearly
            ]
        )
        expected = np.array(
            [
                [0.0, 0.0],
                [41.5, 0.0],
                [52.5, -3.66],
                [52.5, 3.66],
                [47.0, -9.16],
                [36.0, -20.16],
                [52.5, 34.0],
                [54.6, -34.68],
            ]
        )
        np.testing.assert_allclose(
            _wyscout_to_meters(wyscout, 105.0, 68.0), expected, atol=1e-10
        )
        # the markings are in meters, so they do not scale with the pitch size
        np.testing.assert_allclose(
            _wyscout_to_meters(np.array([[90.0, 44.0]]), 100.0, 60.0),
            [[39.0, -3.66]],
            atol=1e-10,
        )
        self.assertAlmostEqual(_meters_to_wyscout_x(11.0, 105.0), 10.0)
        self.assertAlmostEqual(_meters_to_wyscout_x(5.5, 100.0), 6.0)

    def test_get_version(self):
        self.assertEqual(_get_version([{"eventId": 8}]), 2)
        self.assertEqual(_get_version([{"type": {"primary": "pass"}}]), 3)
        with self.assertRaisesRegex(ValueError, "no events"):
            _get_version([])
        with self.assertRaisesRegex(ValueError, "not recognised"):
            _get_version([{"type": "pass"}])

    def test_get_formation(self):
        self.assertEqual(
            _get_formation({"1H": {"0": {"3-4-2-1": {"players": []}}}}), "3421"
        )
        self.assertEqual(_get_formation(None), "")
        self.assertEqual(_get_formation({"2H": {}}), "")

    def test_fix_text(self):
        self.assertEqual(_fix_text("Kylian Mbapp\\u00e9"), "Kylian Mbappé")
        self.assertEqual(_fix_text("Saint-Étienne"), "Saint-Étienne")

    def test_check_input_values(self):
        with self.assertRaises(TypeError):
            _check_input_values(None, "events_loc")
        with self.assertRaisesRegex(ValueError, "json"):
            _check_input_values("events.xml", "events_loc")
        with self.assertRaises(FileNotFoundError):
            _check_input_values("missing.json", "events_loc")

    def test_get_players_duplicate_names(self):
        players = [
            {"player": {"wyId": 1, "firstName": "Same", "lastName": "Name"}},
            {"player": {"wyId": 2, "firstName": "Same", "lastName": "Name"}},
        ]
        result, made_up = _get_players(players, {})
        self.assertEqual(result["full_name"].tolist(), ["Same Name", "Same Name (2)"])
        self.assertTrue(made_up)

    def test_get_players_null_entry(self):
        players = [{"player": {"wyId": 1, "firstName": "A", "lastName": "B"}}, None]
        formation = {"lineup": [{"playerId": 1}, {"playerId": 2}]}
        result, _ = _get_players(players, formation)
        self.assertEqual(result["id"].tolist(), [1, 2])
        self.assertEqual(result["full_name"].tolist(), ["A B", "2"])

    def test_fix_text_invalid_escape(self):
        self.assertEqual(_fix_text("Bad \\u00"), "Bad \\u00")

    def test_is_touch_pass(self):
        touch = {"playerId": 1, "teamId": 1}
        next_event = {"playerId": 2, "teamId": 1, "positions": [{"x": 50, "y": 50}]}
        self.assertTrue(_is_touch_pass(touch, next_event, set(), (51, 49)))
        self.assertFalse(_is_touch_pass(touch, next_event, set(), (60, 49)))
        self.assertFalse(_is_touch_pass(touch, next_event, {1401}, (51, 49)))
        self.assertFalse(_is_touch_pass(touch, None, set(), (51, 49)))
        self.assertFalse(
            _is_touch_pass(touch, {**next_event, "playerId": 1}, set(), (51, 49))
        )

    def test_get_v2_action_type(self):
        self.assertEqual(_get_v2_action_type(3, 33, set()), "shot_freekick")
        self.assertEqual(_get_v2_action_type(7, 72, {1802}), "bad_touch")
        self.assertEqual(_get_v2_action_type(7, 72, {1401}), "interception")
        self.assertEqual(_get_v2_action_type(1, 13, {1401}), "interception")
        self.assertEqual(_get_v2_action_type(3, 30, set()), "corner_short")
        self.assertEqual(_get_v2_action_type(3, 36, {1801}), "throw_in")
        self.assertEqual(_get_v2_action_type(2, 24, {1702}), None)
        self.assertEqual(_get_v2_action_type(1, 13, set()), None)

    def test_get_v2_result(self):
        self.assertEqual(_get_v2_result("foul", 2, 20, {1701}, False), "red_card")
        self.assertEqual(_get_v2_result("foul", 2, 20, {1703}, False), "red_card")
        self.assertEqual(_get_v2_result("shot", 10, 100, {1801}, False), "fail")
        self.assertEqual(_get_v2_result("clearance", 7, 71, set(), False), "success")
        self.assertEqual(_get_v2_result("goalkick", 3, 34, set(), True), None)

    def test_get_v3_action(self):
        def event(**kwargs):
            return {"pass": None, "shot": None, **kwargs}

        pass_info = {"accurate": True, "endLocation": {"x": 60, "y": 50}}
        shot = {"isGoal": False, "bodyPart": "right_foot", "goalZone": "gc"}
        cases = [
            (
                ("throw_in", set(), event(**{"pass": pass_info})),
                ("throw_in", "success", "other"),
            ),
            (
                ("pass", {"head_pass"}, event(**{"pass": pass_info})),
                ("pass", "success", "head"),
            ),
            (
                ("pass", {"hand_pass"}, event(**{"pass": pass_info})),
                ("pass", "success", "other"),
            ),
            (
                ("pass", {"cross"}, event(**{"pass": {**pass_info, "accurate": False}})),
                ("cross", "fail", "foot"),
            ),
            (
                ("goal_kick", set(), event(**{"pass": {"accurate": None}})),
                ("goalkick", None, "foot"),
            ),
            (("corner", {"shot"}, event(shot=shot)), ("shot", "fail", "foot_right")),
            (
                ("corner", set(), event(**{"pass": {**pass_info, "height": None}})),
                ("corner_short", "success", "foot"),
            ),
            (
                ("free_kick", {"free_kick_shot"}, event(shot=shot)),
                ("shot_freekick", "fail", "foot_right"),
            ),
            (("infraction", {"yellow_card"}, event()), (None, None, None)),
            (
                ("infraction", {"foul"}, event(infraction={"redCard": True})),
                ("foul", "red_card", "foot"),
            ),
            (
                (
                    "infraction",
                    {"foul"},
                    event(infraction={"redCard": False, "yellowCard": False}),
                ),
                ("foul", "fail", "foot"),
            ),
            (("interception", {"loss"}, event()), ("interception", "fail", "foot")),
            (
                ("interception", {"recovery"}, event()),
                ("interception", "success", "foot"),
            ),
            (
                (
                    "duel",
                    {"sliding_tackle"},
                    event(groundDuel={"recoveredPossession": False}),
                ),
                ("tackle", "fail", "foot"),
            ),
            (("duel", {"ground_duel"}, event(groundDuel={})), (None, None, None)),
            (
                (
                    "acceleration",
                    {"carry"},
                    event(carry={"endLocation": {"x": 1, "y": 1}}),
                ),
                ("dribble", "success", "foot"),
            ),
            (("acceleration", set(), event()), (None, None, None)),
            (("fairplay", set(), event()), (None, None, None)),
        ]
        for (primary, secondary, ev), expected in cases:
            self.assertEqual(
                _get_v3_action(primary, secondary, ev, False), expected, primary
            )

    def test_get_v3_cards_without_foul(self):
        event = {
            "id": 1,
            "matchPeriod": "1H",
            "minute": 10,
            "second": 0,
            "type": {"primary": "infraction", "secondary": ["red_card"]},
            "location": None,
            "team": {"id": 1},
            "player": {"id": 2},
        }
        rows, cards = _get_v3_rows([event], (105.0, 68.0))
        self.assertEqual(cards, {0: "red_card"})
        self.assertEqual(_get_v3_seconds(event, 1), 600)
        self.assertIsNone(rows[0]["start"])
        self.assertIsNone(_get_v3_location({"x": None, "y": None}))

    def test_fix_v3_locations_blocked_pass(self):
        row = {"action_type": "pass", "action_result": "fail", "start": (50.0, 50.0)}
        event = {"pass": {"height": "blocked", "endLocation": {"x": 60, "y": 50}}}
        _fix_v3_locations(row, event, 5.0)
        self.assertEqual(row["end"], (50.0, 50.0))

    def test_simulation_after_failed_take_on(self):
        def event(sub_type, tags):
            return {
                "eventId": 1 if sub_type == 11 else 2,
                "subEventId": sub_type,
                "eventName": "",
                "subEventName": "",
                "tags": [{"id": tag} for tag in tags],
                "playerId": 1,
                "positions": [{"x": 50, "y": 50}, {"x": 50, "y": 50}],
                "teamId": 1,
                "matchPeriod": "1H",
                "eventSec": 1.0,
                "id": sub_type,
            }

        rows, _ = _get_v2_rows([event(11, [503, 1802]), event(25, [])], (105.0, 68.0))
        self.assertEqual([row["action_type"] for row in rows], ["take_on", None])
