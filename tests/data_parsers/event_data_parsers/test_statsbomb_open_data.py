import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests

from databallpy import get_open_game, get_statsbomb_open_match_ids
from databallpy.data_parsers.event_data_parsers import download_statsbomb_open_game
from databallpy.data_parsers.event_data_parsers.statsbomb_open_data import (
    STATSBOMB_OPEN_DATA_URL,
)

GAME_ID = 3795506
TEST_FILES = "tests/test_data/statsbomb_{}_mirrored_test.json"


class TestStatsbombOpenData(unittest.TestCase):
    """The open data with two matches: a match with 360 data, and a copy
    of it without 360 data."""

    def setUp(self):
        match = json.loads(self._read_test_file("match"))[0]
        match["match_id"] = GAME_ID
        other_match = {
            **match,
            "match_id": 1,
            "match_date": "2019-12-01",
            "match_status_360": "scheduled",
        }
        self.files = {
            "competitions.json": json.dumps([{"competition_id": 55, "season_id": 43}]),
            "matches/55/43.json": json.dumps([match, other_match]),
            f"three-sixty/{GAME_ID}.json": self._read_test_file("360"),
        }
        for game_id in [GAME_ID, 1]:
            self.files[f"events/{game_id}.json"] = self._read_test_file("event")
            self.files[f"lineups/{game_id}.json"] = self._read_test_file("lineup")

        cache_dir = tempfile.TemporaryDirectory()
        self.addCleanup(cache_dir.cleanup)
        self.cache_dir = Path(cache_dir.name)
        for patcher in [
            patch.dict(os.environ, {"DATABALLPY_CACHE_DIR": cache_dir.name}),
            patch("requests.get", side_effect=self._mock_get),
        ]:
            mock = patcher.start()
            self.addCleanup(patcher.stop)
        self.mock_get = mock

    @staticmethod
    def _read_test_file(name):
        return Path(TEST_FILES.format(name)).read_text(encoding="utf-8")

    def _mock_get(self, url, timeout):
        path = url.removeprefix(f"{STATSBOMB_OPEN_DATA_URL}/")
        if path not in self.files:
            error = requests.HTTPError("404 Client Error")
            return Mock(raise_for_status=Mock(side_effect=error))
        return Mock(content=self.files[path].encode("utf-8"))

    def test_get_statsbomb_open_match_ids(self):
        result = get_statsbomb_open_match_ids()
        expected = pd.DataFrame(
            {
                "game_id": [1, GAME_ID],
                "competition": ["Test Cup"] * 2,
                "season": ["2020"] * 2,
                "date": pd.to_datetime(["2019-12-01", "2020-01-01"]).astype(
                    "datetime64[ns]"
                ),
                "home_team": ["Home Team"] * 2,
                "away_team": ["Away Team"] * 2,
                "home_score": [1, 1],
                "away_score": [1, 1],
                "has_360": [False, True],
                "competition_id": [55, 55],
                "season_id": [43, 43],
            }
        )
        pd.testing.assert_frame_equal(result, expected)

        # the second time the overview comes from the cache
        self.mock_get.reset_mock()
        pd.testing.assert_frame_equal(get_statsbomb_open_match_ids(), expected)
        self.mock_get.assert_not_called()

        get_statsbomb_open_match_ids(use_cache=False)
        self.assertEqual(self.mock_get.call_count, 2)

        with self.assertRaises(TypeError):
            get_statsbomb_open_match_ids(use_cache="no")

    def test_download_statsbomb_open_game(self):
        with tempfile.TemporaryDirectory() as directory:
            result = download_statsbomb_open_game(GAME_ID, Path(directory))
            self.assertSetEqual(
                set(result),
                {
                    "event_data_loc",
                    "event_match_loc",
                    "event_lineup_loc",
                    "event_360_loc",
                },
            )
            match = json.loads(
                Path(result["event_match_loc"]).read_text(encoding="utf-8")
            )
            self.assertListEqual([info["match_id"] for info in match], [GAME_ID])

            result = download_statsbomb_open_game(1, Path(directory))
            self.assertNotIn("event_360_loc", result)

    def test_download_statsbomb_open_game_not_in_cached_overview(self):
        all_matches = self.files["matches/55/43.json"]
        self.files["matches/55/43.json"] = json.dumps(json.loads(all_matches)[1:])
        get_statsbomb_open_match_ids()

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "is not in the open data"):
                download_statsbomb_open_game(GAME_ID, Path(directory))

            # the match is added to the open data after the overview is cached
            self.files["matches/55/43.json"] = all_matches
            result = download_statsbomb_open_game(GAME_ID, Path(directory))
            self.assertIn("event_data_loc", result)

    def test_get_open_game(self):
        game = get_open_game(provider="statsbomb", verbose=False)
        self.assertEqual(game.home_team_name, "Home Team")
        self.assertEqual(game.event_data.provider, "statsbomb")
        self.assertGreater(len(game.freeze_frame_data), 0)
        self.assertEqual(len(game.tracking_data), 0)

        # the second time the game comes from the cache
        self.mock_get.reset_mock()
        for game_id in [GAME_ID, str(GAME_ID)]:
            cached_game = get_open_game(provider="statsbomb", game_id=game_id)
            self.assertEqual(cached_game, game)
        self.mock_get.assert_not_called()

        game_without_360 = get_open_game(provider="statsbomb", game_id=1)
        self.assertEqual(len(game_without_360.freeze_frame_data), 0)

    def test_get_open_game_errors(self):
        with self.assertRaisesRegex(ValueError, "should be a number"):
            get_open_game(provider="statsbomb", game_id="J03WMX")
        with self.assertRaisesRegex(ValueError, "is not in the open data"):
            get_open_game(provider="statsbomb", game_id=2)

        # a failed download is not cached
        del self.files[f"events/{GAME_ID}.json"]
        with self.assertRaises(requests.HTTPError):
            get_open_game(provider="statsbomb", game_id=GAME_ID)
        self.assertFalse((self.cache_dir / "StatsBomb" / str(GAME_ID)).exists())
