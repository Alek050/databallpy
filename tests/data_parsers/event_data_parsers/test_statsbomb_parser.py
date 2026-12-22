import json
import os
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

from databallpy.data_parsers.event_data_parsers.statsbomb_parser import (
    _get_cell_offsets,
    _get_dribble_event,
    _get_freeze_frame_data,
    _get_keeper_spells,
    _get_pass_event,
    _get_player_info,
    _get_seconds,
    _get_shot_event,
    _get_statsbomb_spadl_action,
    _load_event_data,
    _load_lineups,
    _load_metadata,
    _location_to_meters,
    _three_sixty_locations_to_meters,
    load_statsbomb_360_data,
    load_statsbomb_event_data,
)
from databallpy.schemas import EventData, FreezeFrameData
from databallpy.utils.constants import SPADL_ACTION_TYPES, SPADL_RESULTS
from databallpy.utils.warnings import DataBallPyWarning
from tests.event_extras_testing import (
    assert_event_extras,
    assert_event_extras_equal,
    to_event_extras,
)
from tests.expected_outcomes import (
    DRIBBLE_EVENTS_STATSBOMB,
    ED_STATSBOMB,
    MD_STATSBOMB,
    PASS_EVENTS_STATSBOMB,
    SHOT_EVENTS_STATSBOMB,
)
from tests.pandas_testing import assert_frame_equal, to_list

ED_STATSBOMB = pd.DataFrame(ED_STATSBOMB.copy())
EXTRAS_STATSBOMB = to_event_extras(
    SHOT_EVENTS_STATSBOMB, PASS_EVENTS_STATSBOMB, DRIBBLE_EVENTS_STATSBOMB
)


class TestStatsbombParser(unittest.TestCase):
    def setUp(self):
        self.event_loc = "tests/test_data/statsbomb_event_test.json"
        self.match_loc = "tests/test_data/statsbomb_match_test.json"
        self.lineup_loc = "tests/test_data/statsbomb_lineup_test.json"
        self.pitch_dimensions = (105.0, 68.0)

    def test_load_statsbomb_event_data_errors(self):
        with self.assertRaises(ValueError):
            load_statsbomb_event_data(
                events_loc=self.event_loc,
                match_loc=self.match_loc,
                lineup_loc="statsbomb_lineup_test.xml",
                pitch_dimensions=(120.0, 80.0),
            )
        with self.assertRaises(TypeError):
            load_statsbomb_event_data(
                events_loc=self.event_loc,
                match_loc=3,
                lineup_loc=self.lineup_loc,
                pitch_dimensions=(120.0, 80.0),
            )
        with self.assertRaises(FileNotFoundError):
            load_statsbomb_event_data(
                events_loc="file_does_not_exist.json",
                match_loc=self.match_loc,
                lineup_loc=self.lineup_loc,
                pitch_dimensions=(120.0, 80.0),
            )
        with self.assertRaises(ValueError):
            load_statsbomb_event_data(
                events_loc=self.event_loc,
                match_loc=self.match_loc,
                lineup_loc=self.lineup_loc,
                pitch_dimensions=(120.0),
            )

    def test_load_metadata(self):
        expected_outcome = MD_STATSBOMB.copy()
        expected_outcome.home_formation = ""
        expected_outcome.away_formation = ""
        result = _load_metadata(
            match_loc=self.match_loc,
            lineup_loc=self.lineup_loc,
            pitch_dimensions=(105.0, 68.0),
        )

        assert expected_outcome == result

    def test_load_metadata_unknown_kick_off(self):
        with open(self.match_loc, "r", encoding="utf-8") as f:
            match = json.load(f)
        match[0]["kick_off"] = None
        with tempfile.TemporaryDirectory() as directory:
            match_loc = os.path.join(directory, "match.json")
            with open(match_loc, "w", encoding="utf-8") as f:
                json.dump(match, f)
            with self.assertWarnsRegex(DataBallPyWarning, "kick-off time"):
                result = _load_metadata(match_loc, self.lineup_loc, (105.0, 68.0))
        self.assertEqual(
            result.periods_frames["start_datetime_ed"].iloc[0],
            pd.Timestamp(match[0]["match_date"], tz="UTC"),
        )

    def test_load_lineups_double_shirt_numbers(self):
        def player(name, number, has_played):
            positions = [{"position_id": 1}] if has_played else []
            return {
                "player_name": name,
                "jersey_number": number,
                "positions": positions,
            }

        lineups = [
            {"lineup": [player("a", 1, False), player("b", 1, True)]},
            {"lineup": [player("c", 0, True), player("d", 0, True)]},
            {"lineup": [player("e", 1, True), player("f", 3, True)]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            lineup_loc = os.path.join(directory, "lineup.json")
            with open(lineup_loc, "w", encoding="utf-8") as f:
                json.dump(lineups, f)
            result, renumbered_players = _load_lineups(lineup_loc)

        # the player that played keeps the number
        numbers = [[p["jersey_number"] for p in team["lineup"]] for team in result]
        self.assertListEqual(numbers, [[2, 1], [0, 1], [1, 3]])
        self.assertListEqual(renumbered_players, ["a (2)", "d (1)"])

    def test_load_metadata_double_shirt_numbers(self):
        with open(self.lineup_loc, "r", encoding="utf-8") as f:
            lineups = json.load(f)
        for player in lineups[0]["lineup"]:
            player["jersey_number"] = 0
        with tempfile.TemporaryDirectory() as directory:
            lineup_loc = os.path.join(directory, "lineup.json")
            with open(lineup_loc, "w", encoding="utf-8") as f:
                json.dump(lineups, f)
            with self.assertWarnsRegex(DataBallPyWarning, "same shirt number"):
                result = _load_metadata(self.match_loc, lineup_loc, (105.0, 68.0))
        self.assertTrue(result.home_players["shirt_num"].is_unique)

    def test_get_player_info(self):
        expected_outcome = MD_STATSBOMB.home_players
        with open(self.lineup_loc, "r", encoding="utf-8") as f:
            input = json.load(f)[0]["lineup"]
        result = _get_player_info(input)
        assert_frame_equal(expected_outcome, result)

    def test_load_event_data(self):
        expected_outcome_event_data = ED_STATSBOMB.copy()

        expected_outcome_metadata = MD_STATSBOMB

        metadata_input = MD_STATSBOMB.copy()
        metadata_input.home_formation = ""
        metadata_input.away_formation = ""

        outcome_event_data, outcome_dbp_events, outcome_metadata = _load_event_data(
            events_loc=self.event_loc,
            metadata=metadata_input,
            pitch_dimensions=(105.0, 68.0),
        )

        assert_event_extras(outcome_dbp_events, outcome_event_data)
        assert_event_extras_equal(outcome_dbp_events, EXTRAS_STATSBOMB)

        assert_frame_equal(outcome_event_data, expected_outcome_event_data, rtol=1e-3)
        assert outcome_metadata == expected_outcome_metadata

    def test_load_event_data_datetime_per_period(self):
        with open(self.event_loc, "r", encoding="utf-8") as f:
            events = json.load(f)
        # the minutes of StatsBomb continue over the periods
        times = [(1, 47, 10), (2, 45, 0), (2, 91, 30), (3, 90, 5)]
        for event, (period, minute, second) in zip(events[2:6], times):
            event.update(
                period=period,
                minute=minute,
                second=second,
                timestamp=f"00:00:{second:02d}.000",
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            events_loc = os.path.join(tmp_dir, "events.json")
            with open(events_loc, "w", encoding="utf-8") as f:
                json.dump(events[:6], f)
            event_data, _, _ = _load_event_data(
                events_loc=events_loc,
                metadata=MD_STATSBOMB.copy(),
                pitch_dimensions=(105.0, 68.0),
            )

        starts = MD_STATSBOMB.periods_frames["start_datetime_ed"]
        assert event_data["period_id"].to_list() == [1, 2, 2, 3]
        assert event_data["datetime"].to_list()[:3] == [
            starts[0] + pd.Timedelta(minutes=47, seconds=10),
            starts[1],
            starts[1] + pd.Timedelta(minutes=46, seconds=30),
        ]
        # the start of extra time is unknown
        assert pd.isna(event_data["datetime"].iloc[3])

    def test_load_statsbomb_event_data(self):
        expected_outcome_event_data = ED_STATSBOMB
        expected_outcome_metadata = MD_STATSBOMB

        outcome_event_data, outcome_metadata, outcome_dbp_events = (
            load_statsbomb_event_data(
                events_loc=self.event_loc,
                match_loc=self.match_loc,
                lineup_loc=self.lineup_loc,
                pitch_dimensions=(105.0, 68.0),
            )
        )

        assert_event_extras(outcome_dbp_events, outcome_event_data)
        assert_event_extras_equal(outcome_dbp_events, EXTRAS_STATSBOMB)

        assert_frame_equal(expected_outcome_event_data, outcome_event_data, rtol=1e-3)
        assert expected_outcome_metadata == outcome_metadata

    def test_get_shot_event(self):
        expected_outcome = {
            "related_event_id": ["7f150524-34b9-45df-9e77-69b10f4205b4"],
            "outcome": False,
            "body_part": "left_foot",
            "possession_type": "open_play",
            "set_piece": "no_set_piece",
            "outcome_str": "miss_off_target",
        }
        with open(self.event_loc, "r", encoding="utf-8") as f:
            input = json.load(f)[4]

        res = _get_shot_event(event=input)
        self.assertDictEqual(res, expected_outcome)

        for outcome, expected in [
            ("Saved Off Target", "miss"),
            ("Saved to Post", "miss_hit_post"),
        ]:
            input["shot"]["outcome"]["name"] = outcome
            res = _get_shot_event(event=input)
            assert res["outcome_str"] == expected

    def test_get_pass_event(self):
        expected_outcome = {
            "related_event_id": ["ec66a787-95e7-41d1-b731-af10506bf2ef"],
            "outcome": False,
            "body_part": "left_foot",
            "possession_type": "corner_kick",
            "set_piece": "corner_kick",
            "receiver_player_id": 109,
            "outcome_str": "unspecified",
            "pass_type": "through_ball",
        }
        with open(self.event_loc, "r", encoding="utf-8") as f:
            input = json.load(f)[2]

        res = _get_pass_event(event=input)
        self.assertDictEqual(res, expected_outcome)

    def test_get_dribble_event(self):
        expected_outcome = {
            "related_event_id": ["8e81973e-0bec-47b0-b898-d190f9ebdacc"],
            "outcome": False,
            "body_part": "unspecified",
            "possession_type": "unspecified",
            "set_piece": "unspecified",
            "duel_type": "unspecified",
            "with_opponent": None,
        }
        with open(self.event_loc, "r", encoding="utf-8") as f:
            input = json.load(f)[5]

        res = _get_dribble_event(event=input)
        self.assertDictEqual(res, expected_outcome)


def _statsbomb_event(name: str, info: dict | None = None) -> dict:
    event = {"type": {"id": 0, "name": name}}
    if info is not None:
        event[name.lower().replace(" ", "_").replace("goal_keeper", "goalkeeper")] = info
    return event


class TestStatsbombSpadl(unittest.TestCase):
    def setUp(self):
        self.event_loc = "tests/test_data/statsbomb_event_test.json"
        self.match_loc = "tests/test_data/statsbomb_match_test.json"
        self.lineup_loc = "tests/test_data/statsbomb_lineup_test.json"

    def test_get_statsbomb_spadl_action(self):
        left_foot = {"body_part": {"name": "Left Foot"}}
        cases = [
            (_statsbomb_event("Pass", {}), ("pass", "success", "foot")),
            (
                _statsbomb_event(
                    "Pass", {"cross": True, "outcome": {"name": "Incomplete"}}
                ),
                ("cross", "fail", "foot"),
            ),
            (
                _statsbomb_event(
                    "Pass",
                    {"type": {"name": "Free Kick"}, "height": {"name": "High Pass"}},
                ),
                ("freekick_crossed", "success", "foot"),
            ),
            (
                _statsbomb_event("Pass", {"type": {"name": "Free Kick"}}),
                ("freekick_short", "success", "foot"),
            ),
            (
                _statsbomb_event("Pass", {"type": {"name": "Corner"}, "cross": True}),
                ("corner_crossed", "success", "foot"),
            ),
            (
                _statsbomb_event("Pass", {"type": {"name": "Corner"}, **left_foot}),
                ("corner_short", "success", "foot_left"),
            ),
            (
                _statsbomb_event(
                    "Pass",
                    {"type": {"name": "Goal Kick"}, "body_part": {"name": "Drop Kick"}},
                ),
                ("goalkick", "success", "foot"),
            ),
            (
                _statsbomb_event("Pass", {"type": {"name": "Throw-in"}}),
                ("throw_in", "success", "other"),
            ),
            (
                _statsbomb_event(
                    "Pass",
                    {
                        "outcome": {"name": "Pass Offside"},
                        "body_part": {"name": "Head"},
                    },
                ),
                ("pass", "offside", "head"),
            ),
            (
                _statsbomb_event("Pass", {"outcome": {"name": "Injury Clearance"}}),
                (None, None, None),
            ),
            (
                _statsbomb_event(
                    "Shot", {"outcome": {"name": "Goal"}, "type": {"name": "Penalty"}}
                ),
                ("shot_penalty", "success", "foot"),
            ),
            (
                _statsbomb_event(
                    "Shot",
                    {
                        "outcome": {"name": "Saved"},
                        "type": {"name": "Free Kick"},
                        "body_part": {"name": "Right Foot"},
                    },
                ),
                ("shot_freekick", "fail", "foot_right"),
            ),
            (
                _statsbomb_event(
                    "Shot",
                    {"outcome": {"name": "Off T"}, "body_part": {"name": "Other"}},
                ),
                ("shot", "fail", "other"),
            ),
            (
                _statsbomb_event("Goal Keeper", {"type": {"name": "Shot Saved"}}),
                ("keeper_save", "success", "other"),
            ),
            (
                _statsbomb_event(
                    "Goal Keeper",
                    {"type": {"name": "Smother"}, "outcome": {"name": "No Touch"}},
                ),
                ("keeper_save", "fail", "other"),
            ),
            (
                _statsbomb_event(
                    "Goal Keeper",
                    {"type": {"name": "Penalty Saved to Post"}, **left_foot},
                ),
                ("keeper_save", "success", "foot_left"),
            ),
            (
                _statsbomb_event(
                    "Goal Keeper",
                    {
                        "type": {"name": "Keeper Sweeper"},
                        "outcome": {"name": "Clear"},
                        **left_foot,
                    },
                ),
                ("clearance", "success", "foot_left"),
            ),
            (
                _statsbomb_event(
                    "Goal Keeper",
                    {"type": {"name": "Keeper Sweeper"}, "outcome": {"name": "Claim"}},
                ),
                ("keeper_claim", "success", "other"),
            ),
            (
                _statsbomb_event(
                    "Goal Keeper",
                    {"type": {"name": "Punch"}, "outcome": {"name": "In Play Danger"}},
                ),
                ("keeper_punch", "fail", "other"),
            ),
            (
                _statsbomb_event("Goal Keeper", {"type": {"name": "Shot Faced"}}),
                (None, None, None),
            ),
            (_statsbomb_event("Foul Committed"), ("foul", "fail", "foot")),
            (
                _statsbomb_event("Foul Committed", {"card": {"name": "Yellow Card"}}),
                ("foul", "yellow_card", "foot"),
            ),
            (
                _statsbomb_event("Foul Committed", {"card": {"name": "Second Yellow"}}),
                ("foul", "red_card", "foot"),
            ),
            (
                _statsbomb_event("Foul Committed", {"card": {"name": "Red Card"}}),
                ("foul", "red_card", "foot"),
            ),
            (
                _statsbomb_event(
                    "Duel", {"type": {"name": "Tackle"}, "outcome": {"name": "Won"}}
                ),
                ("tackle", "success", "foot"),
            ),
            (
                _statsbomb_event(
                    "Duel",
                    {"type": {"name": "Tackle"}, "outcome": {"name": "Lost In Play"}},
                ),
                ("tackle", "fail", "foot"),
            ),
            (
                _statsbomb_event("Duel", {"type": {"name": "Aerial Lost"}}),
                (None, None, None),
            ),
            (
                _statsbomb_event("Interception", {"outcome": {"name": "Lost Out"}}),
                ("interception", "fail", "foot"),
            ),
            (
                _statsbomb_event("Interception", {"outcome": {"name": "Won"}}),
                ("interception", "success", "foot"),
            ),
            (
                _statsbomb_event("Dribble", {"outcome": {"name": "Incomplete"}}),
                ("take_on", "fail", "foot"),
            ),
            (
                _statsbomb_event("Dribble", {"outcome": {"name": "Complete"}}),
                ("take_on", "success", "foot"),
            ),
            (
                _statsbomb_event("Clearance", {"body_part": {"name": "Head"}}),
                ("clearance", "success", "head"),
            ),
            (_statsbomb_event("Carry", {}), ("dribble", "success", "foot")),
            (_statsbomb_event("Own Goal Against"), ("bad_touch", "owngoal", "other")),
            (_statsbomb_event("Miscontrol"), ("bad_touch", "fail", "foot")),
            (_statsbomb_event("Ball Receipt*"), (None, None, None)),
        ]
        for event, expected in cases:
            with self.subTest(event=event):
                self.assertEqual(_get_statsbomb_spadl_action(event), expected)

    def test_get_seconds(self):
        self.assertAlmostEqual(
            _get_seconds({"second": 37, "timestamp": "00:31:37.826"}), 37.826
        )
        self.assertEqual(_get_seconds({"second": 37, "timestamp": "00:31:37"}), 37.0)
        self.assertEqual(_get_seconds({"second": 37}), 37.0)
        self.assertTrue(pd.isna(_get_seconds({"timestamp": "00:31:37.826"})))

    def test_get_cell_offsets(self):
        shot = {"type": {"name": "Shot"}, "location": [100.0, 40.0]}
        high_fidelity_shot = {"type": {"name": "Shot"}, "location": [100.3, 40.0]}
        other = {"type": {"name": "Pass"}, "location": [50.0, 40.0]}
        high_fidelity_other = {"type": {"name": "Pass"}, "location": [50.0, 40.1]}
        no_location = {"type": {"name": "Pass"}}
        cases = [
            ([shot, other, no_location], (0.5, 0.5)),
            ([high_fidelity_shot, other], (0.5, 0.05)),
            ([shot, high_fidelity_other], (0.05, 0.05)),
        ]
        for events, expected in cases:
            with self.subTest(events=events):
                self.assertEqual(_get_cell_offsets(events), expected)

    def test_location_to_meters(self):
        x, y = _location_to_meters([60.5, 40.5], 0.5, (105.0, 68.0), 0.875, 0.85)
        self.assertAlmostEqual(x, 0.0)
        self.assertAlmostEqual(y, 0.0)
        # the y of a 3D shot end location is always detailed to a tenth of a yard
        x, y = _location_to_meters([120.0, 40.05, 1.0], 0.5, (105.0, 68.0), 0.875, 0.85)
        self.assertAlmostEqual(x, 52.0625)
        self.assertAlmostEqual(y, 0.0)

    def test_load_event_data_interception_and_own_goal(self):
        with open(self.event_loc, "r", encoding="utf-8") as f:
            events_json = json.load(f)
        events_json[2]["pass"]["type"] = {"id": 64, "name": "Interception"}
        events_json.append(
            {
                "id": "own-goal-id",
                "period": 1,
                "minute": 10,
                "second": 0,
                "type": {"id": 20, "name": "Own Goal Against"},
                "team": {"id": 2, "name": "Away Team"},
                "player": {"id": 223, "name": "Away Player 23"},
                "location": [5.0, 30.0],
            }
        )
        metadata = MD_STATSBOMB.copy()
        with tempfile.TemporaryDirectory() as tmp_dir:
            events_loc = os.path.join(tmp_dir, "events.json")
            with open(events_loc, "w", encoding="utf-8") as f:
                json.dump(events_json, f)
            event_data, dbp_events, _ = _load_event_data(
                events_loc, metadata, (105.0, 68.0)
            )

        self.assertEqual(len(event_data), len(ED_STATSBOMB) + 2)
        self.assertListEqual(event_data["event_id"].tolist(), list(range(7)))
        interception, intercepting_pass = event_data.iloc[0], event_data.iloc[1]
        self.assertEqual(interception["original_event"], "interception")
        self.assertTrue(pd.isna(interception["databallpy_event"]))
        self.assertEqual(
            to_list(interception[["action_type", "action_result", "action_bodypart"]]),
            ["interception", "success", "foot"],
        )
        self.assertTrue(pd.isna(interception["end_x"]))
        for col in ["original_event_id", "player_id", "team_id", "start_x", "start_y"]:
            self.assertEqual(interception[col], intercepting_pass[col])
        self.assertEqual(intercepting_pass["databallpy_event"], "pass")
        self.assertListEqual(sorted(dbp_events["pass_events"]["event_id"]), [1, 5])

        # the own goal of the away team ends in the away goal on the right side
        own_goal = event_data.iloc[-1]
        self.assertEqual(own_goal["action_result"], "owngoal")
        self.assertEqual(own_goal["action_bodypart"], "other")
        self.assertAlmostEqual(own_goal["end_x"], 52.5)
        self.assertAlmostEqual(own_goal["end_y"], 0.0)

    def test_to_spadl(self):
        event_data, metadata, _ = load_statsbomb_event_data(
            self.event_loc, self.match_loc, self.lineup_loc
        )
        res = EventData(event_data, provider="statsbomb").to_spadl(
            home_team_id=metadata.home_team_id,
            pitch_dimensions=metadata.pitch_dimensions,
            coordinate_system="spadl",
        )
        res = res[res["original_event_id"].notna()].reset_index(drop=True)
        self.assertListEqual(
            [SPADL_ACTION_TYPES[i] for i in res["type_id"]],
            ["corner_crossed", "corner_crossed", "dribble", "shot", "take_on"],
        )
        self.assertListEqual(
            [SPADL_RESULTS[i] for i in res["result_id"]],
            ["fail", "fail", "success", "fail", "fail"],
        )
        # the home team shoots on the goal on the right side
        self.assertAlmostEqual(res.loc[3, "end_x"], 104.95625)


class TestStatsbomb360Parser(unittest.TestCase):
    def setUp(self):
        self.three_sixty_loc = "tests/test_data/statsbomb_360_test.json"
        self.lineup_loc = "tests/test_data/statsbomb_lineup_test.json"
        self.event_data, self.metadata, _ = load_statsbomb_event_data(
            "tests/test_data/statsbomb_event_test.json",
            "tests/test_data/statsbomb_match_test.json",
            self.lineup_loc,
        )
        with open(self.lineup_loc, "r", encoding="utf-8") as f:
            self.lineup_json = json.load(f)
        # the test lineup has no goalkeepers, let the substitutes keep goal
        home_keeper = self.lineup_json[0]["lineup"][2]
        away_keeper = self.lineup_json[1]["lineup"][2]
        home_keeper["positions"] = [
            {
                "position_id": 1,
                "position": "Goalkeeper",
                "from": "00:00",
                "to": None,
                "from_period": 1,
                "to_period": None,
            }
        ]
        away_keeper["positions"] = [
            {
                "position_id": 1,
                "position": "Goalkeeper",
                "from": "00:00",
                "to": "06:00",
                "from_period": 1,
                "to_period": 1,
            }
        ]
        with open(self.three_sixty_loc, "r", encoding="utf-8") as f:
            self.frames_json = json.load(f)

    def _load_with_keepers(self) -> FreezeFrameData:
        with tempfile.TemporaryDirectory() as tmp_dir:
            lineup_loc = os.path.join(tmp_dir, "lineup.json")
            with open(lineup_loc, "w", encoding="utf-8") as f:
                json.dump(self.lineup_json, f)
            return load_statsbomb_360_data(
                self.three_sixty_loc, lineup_loc, self.event_data, self.metadata
            )

    def test_load_statsbomb_360_data(self):
        res = self._load_with_keepers()

        self.assertIsInstance(res, FreezeFrameData)
        self.assertEqual(res.provider, "statsbomb")
        # the carry, the shot and the dribble have a freeze frame, the passes do not
        self.assertEqual(res.index.name, "event_id")
        self.assertListEqual(res.index.to_list(), [1, 2, 3])
        self.assertListEqual(
            res["visible_area"].index.to_list(),
            self.event_data.loc[
                self.event_data["original_event"].isin(["carry", "shot", "dribble"]),
                "event_id",
            ].to_list(),
        )

        slots = [f"u{i}" for i in range(1, 12)]
        expected_columns = ["ball_x", "ball_y"]
        for column_id in ["home_13", "home_18"] + [f"home_{s}" for s in slots]:
            expected_columns += [f"{column_id}_x", f"{column_id}_y"]
        for column_id in ["away_15", "away_23"] + [f"away_{s}" for s in slots]:
            expected_columns += [f"{column_id}_x", f"{column_id}_y"]
        self.assertListEqual(res.columns.to_list(), expected_columns + ["visible_area"])

        # the shot of the home team: the ball is the event location, the actor and
        # the away keeper have their own column, the others are ordered by their
        # distance to the ball
        shot = res.loc[2]
        expected_shot = {
            "ball_x": 47.20625,
            "ball_y": 10.2425,
            "home_18_x": 47.25,
            "home_18_y": 10.2,
            "home_u1_x": 43.75,
            "home_u1_y": 8.5,
            "home_u2_x": 35.0,
            "home_u2_y": -8.5,
            "away_15_x": 50.75,
            "away_15_y": 0.85,
            "away_u1_x": 42.0,
            "away_u1_y": 12.75,
            "away_u2_x": 45.5,
            "away_u2_y": 4.25,
            "away_u3_x": 30.625,
            "away_u3_y": 0.0,
        }
        for column, value in expected_shot.items():
            self.assertAlmostEqual(shot[column], value, msg=column)
        for column in ["home_13_x", "home_u3_x", "home_u11_y", "away_u4_x"]:
            self.assertTrue(np.isnan(shot[column]), msg=column)
        np.testing.assert_allclose(
            shot["visible_area"],
            [[26.25, 25.5], [52.5, 34.0], [52.5, -34.0], [26.25, -25.5], [26.25, 25.5]],
        )

        # the dribble of the away team is mirrored, the home keeper is home_13
        dribble = res.loc[3]
        expected_dribble = {
            "ball_x": -26.20625,
            "ball_y": -11.9425,
            "away_23_x": -26.25,
            "away_23_y": -11.9,
            "away_u1_x": -17.5,
            "away_u1_y": -8.5,
            "home_13_x": -51.625,
            "home_13_y": 0.0,
            "home_u1_x": -30.625,
            "home_u1_y": -17.0,
        }
        for column, value in expected_dribble.items():
            self.assertAlmostEqual(dribble[column], value, msg=column)
        for column in ["home_18_x", "home_u2_x", "away_15_x", "away_u2_x"]:
            self.assertTrue(np.isnan(dribble[column]), msg=column)
        np.testing.assert_allclose(
            dribble["visible_area"],
            [
                [-8.75, -34.0],
                [-52.5, -34.0],
                [-52.5, 34.0],
                [-8.75, 34.0],
                [-8.75, -34.0],
            ],
        )

        carry = res.loc[1]
        self.assertAlmostEqual(carry["home_18_x"], -4.375)
        self.assertAlmostEqual(carry["home_18_y"], 29.75)
        self.assertAlmostEqual(carry["away_u1_x"], 0.0)
        self.assertAlmostEqual(carry["away_u1_y"], 27.2)
        self.assertEqual(carry.drop("visible_area").notna().sum(), 8)

    def test_load_statsbomb_360_data_unknown_keepers(self):
        # without a goalkeeper in the lineup, the keepers are anonymous
        res = load_statsbomb_360_data(
            self.three_sixty_loc, self.lineup_loc, self.event_data, self.metadata
        )
        self.assertNotIn("away_15_x", res.columns)
        self.assertNotIn("home_13_x", res.columns)
        shot = res.loc[2]
        self.assertListEqual(
            [shot[f"away_u{i}_x"] for i in range(1, 5)], [42.0, 45.5, 50.75, 30.625]
        )
        self.assertAlmostEqual(res.loc[3, "home_u2_x"], -51.625)

    def test_load_statsbomb_360_data_pitch_dimensions(self):
        res = load_statsbomb_360_data(
            self.three_sixty_loc,
            self.lineup_loc,
            self.event_data,
            self.metadata,
            pitch_dimensions=(120.0, 80.0),
        )
        # the shot actor is at the statsbomb location of 114.0, 28.0 yards
        self.assertAlmostEqual(res.loc[2, "home_18_x"], 54.0)
        self.assertAlmostEqual(res.loc[2, "home_18_y"], 12.0)

    def test_load_statsbomb_360_data_errors(self):
        with self.assertRaises(TypeError):
            load_statsbomb_360_data(3, self.lineup_loc, self.event_data, self.metadata)
        with self.assertRaises(ValueError):
            load_statsbomb_360_data(
                "statsbomb_360_test.xml",
                self.lineup_loc,
                self.event_data,
                self.metadata,
            )
        with self.assertRaises(FileNotFoundError):
            load_statsbomb_360_data(
                "file_does_not_exist.json",
                self.lineup_loc,
                self.event_data,
                self.metadata,
            )

    def test_get_keeper_spells(self):
        self.assertListEqual(
            _get_keeper_spells(self.lineup_json),
            [
                (1, 13, (1, 0), (np.inf, np.inf)),
                (2, 15, (1, 0), (1, 360)),
            ],
        )

    def test_get_freeze_frame_data_actor_is_keeper(self):
        frame = {
            "event_uuid": "c6f87718-6d76-407e-881e-d162ae2eb154",
            "visible_area": [],
            "freeze_frame": [
                {
                    "teammate": True,
                    "actor": True,
                    "keeper": True,
                    "location": [114.0, 28.0],
                }
            ],
        }
        spells = [(1, 13, (1, 0), (np.inf, np.inf))]
        res = _get_freeze_frame_data(
            [frame], spells, self.event_data, self.metadata, (105.0, 68.0)
        )
        # the actor keeps the column id of the event, the keeper is not added twice
        self.assertAlmostEqual(res.loc[2, "home_18_x"], 47.25)
        self.assertNotIn("home_13_x", res.columns)
        self.assertTrue(np.isnan(res.loc[2, "home_u1_x"]))
        self.assertListEqual(res.loc[2, "visible_area"], [])

    def test_get_freeze_frame_data_actor_reserved_before_keeper(self):
        # a flagged keeper listed before the actor can not take the column of the
        # actor, even when the lineup keeper has the jersey of the actor
        frame = {
            "event_uuid": "c6f87718-6d76-407e-881e-d162ae2eb154",
            "visible_area": [],
            "freeze_frame": [
                {
                    "teammate": True,
                    "actor": False,
                    "keeper": True,
                    "location": [110.0, 30.0],
                },
                {
                    "teammate": True,
                    "actor": True,
                    "keeper": True,
                    "location": [114.0, 28.0],
                },
            ],
        }
        spells = [(1, 18, (1, 0), (np.inf, np.inf))]
        res = _get_freeze_frame_data(
            [frame], spells, self.event_data, self.metadata, (105.0, 68.0)
        )
        self.assertAlmostEqual(res.loc[2, "home_18_x"], 47.25)
        self.assertAlmostEqual(res.loc[2, "home_18_y"], 10.2)
        self.assertAlmostEqual(res.loc[2, "home_u1_x"], 43.75)
        self.assertAlmostEqual(res.loc[2, "home_u1_y"], 8.5)

    def test_get_freeze_frame_data_multiple_keepers_flagged(self):
        frames = json.loads(json.dumps(self.frames_json))
        frames[1]["freeze_frame"].append(
            {
                "teammate": False,
                "actor": False,
                "keeper": True,
                "location": [117.0, 41.0],
            }
        )
        spells = [(2, 15, (1, 0), (np.inf, np.inf))]
        res = _get_freeze_frame_data(
            frames, spells, self.event_data, self.metadata, (105.0, 68.0)
        )
        # it is unknown which of the two flagged players is the keeper
        self.assertNotIn("away_15_x", res.columns)
        self.assertEqual(res.loc[2, [f"away_u{i}_x" for i in range(1, 12)]].count(), 5)
        self.assertAlmostEqual(res.loc[2, "home_18_x"], 47.25)

    def test_get_freeze_frame_data_keeper_substitution_and_dismissal(self):
        # the keeper of the away team is replaced at 48:00 in the second half
        spells = [
            (2, 1, (1, 0), (2, 2880)),
            (2, 15, (2, 2880), (np.inf, np.inf)),
        ]
        event_data = self.event_data.copy()
        event_data.loc[2, "period_id"] = 2
        for minutes, expected_keeper in [(47, "away_1"), (50, "away_15")]:
            event_data.loc[2, "minutes"] = minutes
            res = _get_freeze_frame_data(
                self.frames_json, spells, event_data, self.metadata, (105.0, 68.0)
            )
            self.assertAlmostEqual(res.loc[2, f"{expected_keeper}_x"], 50.75)
            self.assertAlmostEqual(res.loc[2, f"{expected_keeper}_y"], 0.85)
            self.assertEqual(res.loc[2, "away_u4_x":"away_u11_y"].count(), 0)

        # after a red card of the keeper there is no keeper in the lineup
        res = _get_freeze_frame_data(
            self.frames_json, spells[:1], event_data, self.metadata, (105.0, 68.0)
        )
        self.assertNotIn("away_1_x", res.columns)
        self.assertAlmostEqual(res.loc[2, "away_u3_x"], 50.75)

    def test_get_freeze_frame_data_missing_ball_location(self):
        event_data = self.event_data.copy()
        event_data.loc[2, "start_x"] = np.nan
        res = _get_freeze_frame_data(
            self.frames_json, [], event_data, self.metadata, (105.0, 68.0)
        )
        # without a ball location the anonymous players keep the 360 file order
        self.assertTrue(np.isnan(res.loc[2, "ball_x"]))
        self.assertListEqual(
            [res.loc[2, f"away_u{i}_x"] for i in range(1, 5)],
            [30.625, 45.5, 50.75, 42.0],
        )

    def test_get_freeze_frame_data_too_many_players(self):
        frame = {
            "event_uuid": "c6f87718-6d76-407e-881e-d162ae2eb154",
            "visible_area": [],
            "freeze_frame": [
                {
                    "teammate": False,
                    "actor": False,
                    "keeper": False,
                    "location": [100.0 + i, 40.0],
                }
                for i in range(12)
            ],
        }
        # the dribble has 12 unidentified home players too, one warning for the game
        dribble_frame = {
            "event_uuid": "5790f82e-c1d3-4cff-aa3a-f4d46b0a18e8",
            "visible_area": [],
            "freeze_frame": frame["freeze_frame"],
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _get_freeze_frame_data(
                [frame, dribble_frame], [], self.event_data, self.metadata, (105.0, 68.0)
            )
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, DataBallPyWarning)
        self.assertIn("The freeze frames of 2 events", str(caught[0].message))
        # the player furthest from the ball (at x=35.0) is dropped
        self.assertAlmostEqual(res.loc[2, "away_u1_x"], 44.625)
        self.assertAlmostEqual(res.loc[2, "away_u11_x"], 35.875)
        self.assertNotIn(35.0, res.loc[2, "away_u1_x":"away_u11_y"].to_list())

    def test_get_freeze_frame_data_shared_event_id(self):
        # passes that intercept the ball are two events with the same statsbomb id
        event_data = self.event_data.copy()
        event_data.loc[1, "original_event_id"] = event_data.loc[2, "original_event_id"]
        # the frame of the carry has no event anymore
        with self.assertWarnsRegex(DataBallPyWarning, "1 of the 3 freeze frames"):
            res = _get_freeze_frame_data(
                self.frames_json, [], event_data, self.metadata, (105.0, 68.0)
            )
        self.assertListEqual(res.index.to_list(), [1, 2, 3])
        self.assertAlmostEqual(res.loc[1, "home_18_x"], 47.25)
        self.assertAlmostEqual(res.loc[1, "ball_x"], -4.41875)
        self.assertAlmostEqual(res.loc[2, "ball_x"], 47.20625)

    def test_get_freeze_frame_data_renumbered_event_ids(self):
        # get_game renumbers the event ids when carries are added, the freeze frames
        # are linked on the statsbomb id and take the event_id of the event data
        event_data = self.event_data.copy()
        event_data["event_id"] += 10
        res = _get_freeze_frame_data(
            self.frames_json, [], event_data, self.metadata, (105.0, 68.0)
        )
        self.assertListEqual(res.index.to_list(), [11, 12, 13])
        self.assertAlmostEqual(res.loc[12, "home_18_x"], 47.25)

    def test_get_freeze_frame_data_no_frames(self):
        res = _get_freeze_frame_data(
            [], [], self.event_data, self.metadata, (105.0, 68.0)
        )
        self.assertIsInstance(res, FreezeFrameData)
        self.assertEqual(len(res), 0)
        self.assertEqual(res.index.name, "event_id")
        self.assertIn("home_u11_y", res.columns)
        self.assertIn("visible_area", res.columns)

    def test_load_statsbomb_360_data_unmatched_frames(self):
        # the frames of the second half test game are not in this event data
        second_half_loc = "tests/test_data/statsbomb_360_second_half_test.json"
        with open(second_half_loc, "r", encoding="utf-8") as f:
            frames = self.frames_json + json.load(f)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _get_freeze_frame_data(
                frames, [], self.event_data, self.metadata, (105.0, 68.0)
            )
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, DataBallPyWarning)
        self.assertEqual(
            str(caught[0].message),
            "2 of the 5 freeze frames in the 360 file could not be matched to an "
            "event in the event data and are ignored.",
        )
        self.assertListEqual(res.index.to_list(), [1, 2, 3])

    def test_load_statsbomb_360_data_other_game(self):
        with self.assertWarnsRegex(
            DataBallPyWarning,
            "2 of the 2 freeze frames .* Is the 360 file of the same game",
        ):
            res = load_statsbomb_360_data(
                "tests/test_data/statsbomb_360_second_half_test.json",
                self.lineup_loc,
                self.event_data,
                self.metadata,
            )
        self.assertIsInstance(res, FreezeFrameData)
        self.assertEqual(len(res), 0)


class TestStatsbomb360MirroredFrames(unittest.TestCase):
    """Made-up events in the format of StatsBomb, of which some 360 frames are a copy
    of the frame of an opponent's event, like in the data of StatsBomb."""

    def setUp(self):
        test_data = "tests/test_data/statsbomb_{}_mirrored_test.json"
        self.three_sixty_loc = test_data.format("360")
        self.lineup_loc = test_data.format("lineup")
        self.event_data, self.metadata, _ = load_statsbomb_event_data(
            test_data.format("event"), test_data.format("match"), self.lineup_loc
        )
        with open(self.three_sixty_loc, "r", encoding="utf-8") as f:
            self.frames_json = json.load(f)
        self.event_ids = dict(
            zip(self.event_data["original_event_id"], self.event_data["event_id"])
        )
        with open(self.lineup_loc, "r", encoding="utf-8") as f:
            self.spells = _get_keeper_spells(json.load(f))

    def _load(
        self, frames_json: list, event_data: pd.DataFrame | None = None
    ) -> FreezeFrameData:
        return _get_freeze_frame_data(
            frames_json,
            self.spells,
            self.event_data if event_data is None else event_data,
            self.metadata,
            (105.0, 68.0),
        )

    def _frame(self, frames: list, event_id: str) -> dict:
        return next(frame for frame in frames if frame["event_uuid"] == event_id)

    def _add_clearance_copy(self, seconds_later: float) -> tuple[list, pd.DataFrame]:
        # the foul won by home_14 becomes a second event of the home team with the frame of
        # the clearance of home_19, some seconds after the clearance
        frames = json.loads(json.dumps(self.frames_json))
        foul_won_frame = self._frame(frames, "3f98e277-4cbd-47ad-9c90-a9587403e430")
        clearance_frame = self._frame(frames, "8d116ece-1738-47d9-bd9c-172411e20b8f")
        foul_won_frame["freeze_frame"] = json.loads(
            json.dumps(clearance_frame["freeze_frame"])
        )
        event_data = self.event_data.copy()
        clearance = event_data["original_event_id"] == clearance_frame["event_uuid"]
        foul_won = event_data["original_event_id"] == foul_won_frame["event_uuid"]
        for column in ["period_id", "minutes", "seconds", "start_x", "start_y"]:
            event_data.loc[foul_won, column] = event_data.loc[clearance, column].iloc[0]
        event_data.loc[foul_won, "seconds"] += seconds_later
        return frames, event_data

    def _players(self, row: pd.Series, side: str) -> list[tuple]:
        columns = [c[:-2] for c in row.index if c.startswith(side) and c.endswith("x")]
        return sorted(
            (round(row[f"{c}_x"], 6), round(row[f"{c}_y"], 6))
            for c in columns
            if not np.isnan(row[f"{c}_x"])
        )

    def _assert_same_players(self, row: pd.Series, expected_row: pd.Series):
        for side in ["home", "away"]:
            self.assertListEqual(
                self._players(row, side), self._players(expected_row, side)
            )
        np.testing.assert_allclose(row["visible_area"], expected_row["visible_area"])

    def test_no_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = load_statsbomb_360_data(
                self.three_sixty_loc, self.lineup_loc, self.event_data, self.metadata
            )
        self.assertEqual(len(res), 8)

    def test_mirrored_locations(self):
        # home_14 wins a foul from away_3, the frame of home_14 has the locations of the
        # frame of away_3, with the inverse teammate flags
        res = self._load(self.frames_json)
        foul_won = res.loc[self.event_ids["3f98e277-4cbd-47ad-9c90-a9587403e430"]]
        foul = res.loc[self.event_ids["907a70c3-1012-4037-b64c-e4228c38fb29"]]

        # home_14 is close to the location of the event (instead of on the
        # other half), and the players and the visible area are the same as in the
        # frame of away_3
        self.assertAlmostEqual(foul_won["home_14_x"], 36.471401, places=5)
        self.assertAlmostEqual(foul_won["home_14_y"], -10.499233, places=5)
        self.assertLess(
            np.hypot(
                foul_won["home_14_x"] - foul_won["ball_x"],
                foul_won["home_14_y"] - foul_won["ball_y"],
            ),
            2.0,
        )
        self._assert_same_players(foul_won, foul)
        # away_1 keeps goal on the right side
        self.assertAlmostEqual(foul_won["away_1_x"], foul["away_1_x"])
        self.assertGreater(foul_won["away_1_x"], 45.0)

    def test_frame_of_opponent_event(self):
        # away_19 loses a duel to home_19, the frame of away_19 is the frame of the
        # clearance of home_19 with the same teammate and actor flags
        res = self._load(self.frames_json)
        clearance = res.loc[self.event_ids["8d116ece-1738-47d9-bd9c-172411e20b8f"]]
        for event_id in [
            "36f675cc-81e7-4ef5-a8e2-5d940ed90475",  # duel of away_19
            "92276658-1e27-41c0-8a6a-63ec24ede6a4",  # ball receipt of away_19
        ]:
            row = res.loc[self.event_ids[event_id]]
            # the actor location is given to home_19, not to away_19
            self.assertAlmostEqual(row["home_19_x"], -36.908307, places=4)
            self.assertAlmostEqual(row["home_19_y"], -26.707313, places=4)
            self.assertAlmostEqual(row["home_21_x"], clearance["home_21_x"])
            self._assert_same_players(row, clearance)
        self.assertNotIn("away_19_x", res.columns)

        duel = res.loc[self.event_ids["36f675cc-81e7-4ef5-a8e2-5d940ed90475"]]
        self.assertAlmostEqual(duel["ball_x"], -36.96875)
        self.assertAlmostEqual(duel["ball_y"], -26.6475)

    def test_copy_of_a_copy(self):
        # the actor of the foul won by home_9 is not at the event location, the
        # frame of the foul of away_6 has the same locations, but that frame is a
        # copy itself: home_9 is the actor, so the foul won stays as it is
        res = self._load(self.frames_json)
        foul_won = res.loc[self.event_ids["9531985d-5d9d-49f8-9818-e811892f902b"]]
        receipt = res.loc[self.event_ids["ae97ba94-d0ed-482f-8f6d-05584ef8aa38"]]
        foul = res.loc[self.event_ids["18f135d2-5f55-4203-b018-50c5a38fd547"]]
        for row in [foul_won, foul]:
            self.assertAlmostEqual(row["home_9_x"], 28.744221, places=5)
            self.assertAlmostEqual(row["home_9_y"], -6.034109, places=5)
            self._assert_same_players(row, receipt)
        # the actor of the frame of away_6 is home_9, away_6 is anonymous
        self.assertNotIn("away_6_x", res.columns)

    def test_no_opponent_frame_with_same_locations(self):
        # without the frame of away_3, the frame of home_14 is used as it is
        frames = [
            frame
            for frame in self.frames_json
            if frame["event_uuid"] != "907a70c3-1012-4037-b64c-e4228c38fb29"
        ]
        res = self._load(frames)
        foul_won = res.loc[self.event_ids["3f98e277-4cbd-47ad-9c90-a9587403e430"]]
        self.assertAlmostEqual(foul_won["home_14_x"], -36.471401, places=5)
        self.assertAlmostEqual(foul_won["home_14_y"], 10.499233, places=5)

    def test_flags_neither_same_nor_inverse(self):
        frames = json.loads(json.dumps(self.frames_json))
        frame = next(
            frame
            for frame in frames
            if frame["event_uuid"] == "3f98e277-4cbd-47ad-9c90-a9587403e430"
        )
        frame["freeze_frame"][0]["teammate"] = not frame["freeze_frame"][0]["teammate"]
        res = self._load(frames)
        foul_won = res.loc[self.event_ids["3f98e277-4cbd-47ad-9c90-a9587403e430"]]
        self.assertAlmostEqual(foul_won["home_14_x"], -36.471401, places=5)

    def test_distant_opponent_frame_with_same_locations(self):
        # the frame of away_3 is not used when it is in another period or too long
        # before the foul won by home_14
        foul = self.event_data["original_event_id"] == (
            "907a70c3-1012-4037-b64c-e4228c38fb29"
        )
        for column, value in [("period_id", 2), ("seconds", 3.0)]:
            event_data = self.event_data.copy()
            event_data.loc[foul, column] = value
            res = self._load(self.frames_json, event_data)
            foul_won = res.loc[self.event_ids["3f98e277-4cbd-47ad-9c90-a9587403e430"]]
            self.assertAlmostEqual(foul_won["home_14_x"], -36.471401, places=5)

    def test_nearest_opponent_frame_is_used(self):
        frames, event_data = self._add_clearance_copy(seconds_later=1.0)
        res = self._load(frames, event_data)
        duel = res.loc[self.event_ids["36f675cc-81e7-4ef5-a8e2-5d940ed90475"]]
        # the clearance of home_19 is nearer in time than the copy for home_14
        self.assertAlmostEqual(duel["home_19_x"], -36.908307, places=4)
        self.assertTrue(np.isnan(duel["home_14_x"]))

    def test_nearest_opponent_frames_disagree_on_actor(self):
        frames, event_data = self._add_clearance_copy(seconds_later=0.0)
        res = self._load(frames, event_data)
        duel = res.loc[self.event_ids["36f675cc-81e7-4ef5-a8e2-5d940ed90475"]]
        # home_19 and home_14 are both the actor at the same time, so the frame of
        # away_19 is used as it is: away_19 is the actor, on the wrong half
        self.assertAlmostEqual(duel["away_19_x"], 36.908307, places=4)
        self.assertAlmostEqual(duel["away_19_y"], 26.707313, places=4)
        self.assertTrue(np.isnan(duel["home_19_x"]))

    def test_same_teammate_flags_other_actor(self):
        # the duel of away_19 has the teammate flags of the frame of home_19, but
        # another actor: the frame is not a full copy and not mirrored either
        frames = json.loads(json.dumps(self.frames_json))
        players = self._frame(frames, "36f675cc-81e7-4ef5-a8e2-5d940ed90475")[
            "freeze_frame"
        ]
        actor = next(i for i, player in enumerate(players) if player["actor"])
        other = next(
            i
            for i, player in enumerate(players)
            if player["teammate"] and not player["actor"] and not player["keeper"]
        )
        players[actor]["actor"], players[other]["actor"] = False, True
        res = self._load(frames)
        duel = res.loc[self.event_ids["36f675cc-81e7-4ef5-a8e2-5d940ed90475"]]
        expected = _three_sixty_locations_to_meters(
            np.array([players[other]["location"]]), (105.0, 68.0), is_home=False
        )[0]
        self.assertAlmostEqual(duel["away_19_x"], expected[0])
        self.assertAlmostEqual(duel["away_19_y"], expected[1])
        self.assertTrue(np.isnan(duel["home_19_x"]))
        # the ball receipt of away_19 still gets the frame of home_19
        receipt = res.loc[self.event_ids["92276658-1e27-41c0-8a6a-63ec24ede6a4"]]
        self.assertAlmostEqual(receipt["home_19_x"], -36.908307, places=4)
