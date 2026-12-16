import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from databallpy import get_game
from databallpy.data_parsers.event_data_parsers.statsbomb_api import (
    _import_statsbombpy,
)
from databallpy.utils.warnings import DataBallPyWarning

GAME_ID = 3795506
IDS = {
    "event_data_provider": "statsbomb",
    "event_game_id": GAME_ID,
    "event_competition_id": 55,
    "event_season_id": 43,
}
CREDENTIALS = {"user": "test_user", "passwd": "test_password"}
TEST_FILES = "tests/test_data/statsbomb_{}_mirrored_test.json"


class TestStatsbombApi(unittest.TestCase):
    """The requests of statsbombpy are mocked, so statsbombpy itself is used."""

    def setUp(self):
        self.responses = {
            "competitions/55/seasons/43/matches": self._read_test_file("match"),
            f"lineups/{GAME_ID}": self._read_test_file("lineup"),
            f"events/{GAME_ID}": self._read_test_file("event"),
            f"360-frames/{GAME_ID}": self._read_test_file("360"),
        }
        self.used_credentials = []
        # imported before it is patched, so the cache of statsbombpy is turned off
        _import_statsbombpy()
        patcher = patch(
            "statsbombpy.api_client.get_resource", side_effect=self._mock_get_resource
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _read_test_file(name):
        return json.loads(Path(TEST_FILES.format(name)).read_text(encoding="utf-8"))

    def _mock_get_resource(self, url, creds):
        self.used_credentials.append(creds)
        # url: {host}/api/{version}/{path}, statsbombpy gives [] for failed requests
        return self.responses.get(url.split("/api/")[1].partition("/")[2], [])

    def test_get_game_from_statsbomb_api(self):
        game = get_game(**IDS, event_credentials=CREDENTIALS)
        expected_game = get_game(
            event_data_loc=TEST_FILES.format("event"),
            event_match_loc=TEST_FILES.format("match"),
            event_lineup_loc=TEST_FILES.format("lineup"),
            event_data_provider="statsbomb",
            event_360_loc=TEST_FILES.format("360"),
        )
        self.assertEqual(game, expected_game)
        self.assertGreater(len(game.freeze_frame_data), 0)
        self.assertTrue(all(creds == CREDENTIALS for creds in self.used_credentials))

    def test_get_game_from_statsbomb_api_credentials_from_environment(self):
        environment = {"SB_USERNAME": "env_user", "SB_PASSWORD": "env_password"}
        with patch.dict(os.environ, environment):
            get_game(**IDS)
        expected = {"user": "env_user", "passwd": "env_password"}
        self.assertTrue(all(creds == expected for creds in self.used_credentials))

    def test_get_game_from_statsbomb_api_without_360_data(self):
        self.responses[f"360-frames/{GAME_ID}"] = []
        with self.assertWarnsRegex(DataBallPyWarning, "no 360 data"):
            game = get_game(**IDS, event_credentials=CREDENTIALS)
        self.assertEqual(len(game.freeze_frame_data), 0)

    def test_get_game_from_statsbomb_api_not_available(self):
        with self.assertRaisesRegex(ValueError, "is not found"):
            get_game(**{**IDS, "event_game_id": 1}, event_credentials=CREDENTIALS)

        del self.responses[f"events/{GAME_ID}"]
        with self.assertRaisesRegex(ValueError, "no lineups or events"):
            get_game(**IDS, event_credentials=CREDENTIALS)

    def test_get_game_from_statsbomb_api_wrong_input(self):
        with self.assertRaisesRegex(TypeError, "event_season_id must be an integer"):
            get_game(**{**IDS, "event_season_id": "43"}, event_credentials=CREDENTIALS)
        with self.assertRaisesRegex(TypeError, "event_credentials must be a dict"):
            get_game(**IDS, event_credentials="test_password")
        with self.assertRaisesRegex(ValueError, "'user' and 'passwd'") as error:
            get_game(**IDS, event_credentials={"password": "test_password"})
        self.assertNotIn("test_password", str(error.exception))

    def test_get_game_from_statsbomb_api_wrong_combination(self):
        with self.assertRaisesRegex(ValueError, "only supported with statsbomb"):
            get_game(**{**IDS, "event_data_provider": "opta"})
        with self.assertRaisesRegex(ValueError, "Please provide event_game_id"):
            get_game(event_data_provider="statsbomb", event_game_id=GAME_ID)
        with self.assertRaisesRegex(ValueError, "not both"):
            get_game(**IDS, event_data_loc=TEST_FILES.format("event"))

    def test_get_game_from_statsbomb_api_with_tracking_data(self):
        # the players are matched by shirt number, the tracking data has 1 and 2
        lineups = self.responses[f"lineups/{GAME_ID}"]
        for team in lineups:
            team["lineup"] = team["lineup"][:2]
            for shirt_num, player in enumerate(team["lineup"], start=1):
                player["jersey_number"] = shirt_num
        tracking = {
            "tracking_data_loc": "tests/test_data/tracab_td_test.dat",
            "tracking_metadata_loc": "tests/test_data/tracab_metadata_test.xml",
            "tracking_data_provider": "tracab",
            "check_quality": False,
            "verbose": False,
            "period_id": 1,
        }
        game = get_game(**IDS, **tracking, event_credentials=CREDENTIALS)

        with tempfile.TemporaryDirectory() as directory:
            lineup_loc = Path(directory) / "lineup.json"
            lineup_loc.write_text(json.dumps(lineups), encoding="utf-8")
            expected_game = get_game(
                event_data_loc=TEST_FILES.format("event"),
                event_match_loc=TEST_FILES.format("match"),
                event_lineup_loc=str(lineup_loc),
                event_data_provider="statsbomb",
                event_360_loc=TEST_FILES.format("360"),
                **tracking,
            )
        self.assertEqual(game, expected_game)
        self.assertEqual(set(game.tracking_data["period_id"]), {1})
        self.assertGreater(len(game.event_data), 0)
        self.assertGreater(len(game.freeze_frame_data), 0)
        self.assertIn("home_34_x", game.tracking_data.columns)

    def test_statsbombpy_not_installed(self):
        with patch.dict(sys.modules, {"statsbombpy": None}):
            with self.assertRaisesRegex(ImportError, "databallpy\\[statsbombpy\\]"):
                get_game(**IDS, event_credentials=CREDENTIALS)

    def test_statsbombpy_does_not_cache_all_requests(self):
        # in a new process, since statsbombpy is already imported in this one
        code = (
            "import sys, requests, databallpy\n"
            "from databallpy.data_parsers.event_data_parsers import statsbomb_api\n"
            "assert 'statsbombpy' not in sys.modules\n"
            "session = requests.Session\n"
            "statsbomb_api._import_statsbombpy()\n"
            "assert 'statsbombpy' in sys.modules\n"
            "assert requests.Session is session\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
