import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests

from databallpy import get_open_game, get_wyscout_open_match_ids
from databallpy.data_parsers.event_data_parsers import download_wyscout_open_game
from databallpy.data_parsers.event_data_parsers.wyscout_open_data import (
    COMPETITIONS,
    WYSCOUT_OPEN_DATA_URL,
)

GAME_ID = 1001
V2_EVENTS_LOC = "tests/test_data/wyscout_v2_events_test.json"
V2_MATCH_LOC = "tests/test_data/wyscout_v2_match_test.json"


class TestWyscoutOpenData(unittest.TestCase):
    """The open data with two matches: the made-up match in the World Cup, and a copy
    of it with an escaped team name in the Premier League."""

    def setUp(self):
        match = json.loads(Path(V2_MATCH_LOC).read_text(encoding="utf-8"))
        other_match = {
            **match,
            "wyId": 2,
            "dateutc": "2019-12-01 15:00:00",
            "label": "Saint-\\u00c9tienne - Away Team, 1 - 1",
            "duration": "Regular",
        }
        matches = {name: [] for name in COMPETITIONS}
        matches["World_Cup"] = [match]
        matches["England"] = [other_match]
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zip_file:
            for name, content in matches.items():
                zip_file.writestr(f"matches_{name}.json", json.dumps(content))

        self.files = {
            "raw_data/matches.zip": buffer.getvalue(),
            f"processed-v2/files/{GAME_ID}.json": Path(V2_EVENTS_LOC).read_bytes(),
        }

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

    def _mock_get(self, url, timeout):
        path = url.removeprefix(f"{WYSCOUT_OPEN_DATA_URL}/")
        if path not in self.files:
            error = requests.HTTPError("404 Client Error")
            return Mock(raise_for_status=Mock(side_effect=error))
        return Mock(content=self.files[path])

    def test_get_wyscout_open_match_ids(self):
        result = get_wyscout_open_match_ids()
        expected = pd.DataFrame(
            {
                "game_id": [2, GAME_ID],
                "competition": ["Premier League", "World Cup"],
                "season": ["2017/2018", "2018"],
                "date": pd.to_datetime(
                    ["2019-12-01 15:00:00", "2020-01-01 15:00:00"]
                ).astype("datetime64[ns]"),
                "home_team": ["Saint-Étienne", "Home Team"],
                "away_team": ["Away Team", "Away Team"],
                # the score after extra time for the World Cup match
                "home_score": [1, 2],
                "away_score": [1, 1],
            }
        )
        pd.testing.assert_frame_equal(result, expected)

        # the second time the overview comes from the cache
        self.mock_get.reset_mock()
        pd.testing.assert_frame_equal(get_wyscout_open_match_ids(), expected)
        self.mock_get.assert_not_called()

        get_wyscout_open_match_ids(use_cache=False)
        self.assertEqual(self.mock_get.call_count, 1)

        with self.assertRaises(TypeError):
            get_wyscout_open_match_ids(use_cache="no")

    def test_download_wyscout_open_game(self):
        with tempfile.TemporaryDirectory() as directory:
            result = download_wyscout_open_game(GAME_ID, Path(directory))
            self.assertEqual(set(result), {"event_data_loc", "event_match_loc"})
            match = json.loads(Path(result["event_match_loc"]).read_text())
            self.assertEqual(match["wyId"], GAME_ID)
            self.assertEqual(
                Path(result["event_data_loc"]).read_bytes(),
                Path(V2_EVENTS_LOC).read_bytes(),
            )

            with self.assertRaisesRegex(ValueError, "is not in the open data"):
                download_wyscout_open_game(3, Path(directory))

    def test_get_open_game(self):
        game = get_open_game(provider="wyscout", game_id=GAME_ID, verbose=False)
        self.assertEqual(game.home_team_name, "Home Team")
        self.assertEqual(game.event_data.provider, "wyscout")
        self.assertEqual(len(game.tracking_data), 0)
        self.assertTrue((self.cache_dir / "Wyscout" / str(GAME_ID)).is_dir())

        # the second time the game comes from the cache
        self.mock_get.reset_mock()
        for game_id in [GAME_ID, str(GAME_ID)]:
            cached_game = get_open_game(provider="wyscout", game_id=game_id)
            self.assertEqual(cached_game, game)
        self.mock_get.assert_not_called()

    def test_get_open_game_errors(self):
        with self.assertRaisesRegex(ValueError, "should be a number"):
            get_open_game(provider="wyscout", game_id="J03WMX")
        with self.assertRaisesRegex(ValueError, "is not in the open data"):
            get_open_game(provider="wyscout", game_id=3)

        # a failed download is not cached
        del self.files[f"processed-v2/files/{GAME_ID}.json"]
        with self.assertRaises(requests.HTTPError):
            get_open_game(provider="wyscout", game_id=GAME_ID)
        self.assertFalse((self.cache_dir / "Wyscout" / str(GAME_ID)).exists())

        # the default game is the final of the 2018 World Cup
        with self.assertRaisesRegex(ValueError, "2058017 is not in the open data"):
            get_open_game(provider="wyscout")
