import json
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from databallpy.game import _serialize_numpy_number
from databallpy.schemas import FreezeFrameData, TrackingData
from databallpy.utils.constants import MISSING_INT, SPADL_COLUMNS
from databallpy.utils.get_game import _decode_json_column, get_game, get_saved_game
from tests.pandas_testing import assert_frame_equal, assert_series_equal


class TestGameSerialization(unittest.TestCase):
    def _get_ma_game(self, provider="opta"):
        return get_game(
            event_data_loc="tests/test_data/ma13_test.xml",
            event_metadata_loc="tests/test_data/ma2_test.xml",
            event_data_provider=provider,
        )

    def _assert_round_trip(self, game):
        original = game.copy()
        with tempfile.TemporaryDirectory() as path:
            game.save_game(name="game", path=path, verbose=False)
            saved_game = get_saved_game(name="game", path=path)

        self.assertEqual(game, original)
        self.assertEqual(saved_game, original)
        assert_frame_equal(saved_game.event_data, original.event_data)
        assert_frame_equal(saved_game.pass_events, original.pass_events)
        return saved_game

    def test_freeze_frame_data_round_trip(self):
        game = get_game(
            event_data_loc="tests/test_data/statsbomb_event_test.json",
            event_match_loc="tests/test_data/statsbomb_match_test.json",
            event_lineup_loc="tests/test_data/statsbomb_lineup_test.json",
            event_data_provider="statsbomb",
            event_360_loc="tests/test_data/statsbomb_360_test.json",
        )
        self.assertEqual(len(game.freeze_frame_data), 3)
        with tempfile.TemporaryDirectory() as path:
            game.save_game(name="game", path=path, verbose=False)
            self.assertTrue(
                os.path.exists(os.path.join(path, "game", "freeze_frame_data.parquet"))
            )
            saved_game = get_saved_game(name="game", path=path)

        self.assertEqual(saved_game, game)
        self.assertEqual(saved_game.freeze_frame_data.provider, "statsbomb")
        assert_frame_equal(saved_game.freeze_frame_data, game.freeze_frame_data)
        self.assertEqual(
            saved_game.freeze_frame_data.loc[2, "visible_area"],
            game.freeze_frame_data.loc[2, "visible_area"],
        )

        # games without freeze frames are saved and loaded as before
        game.freeze_frame_data = FreezeFrameData()
        with tempfile.TemporaryDirectory() as path:
            game.save_game(name="game", path=path, verbose=False)
            self.assertFalse(
                os.path.exists(os.path.join(path, "game", "freeze_frame_data.parquet"))
            )
            saved_game = get_saved_game(name="game", path=path)
        self.assertEqual(len(saved_game.freeze_frame_data), 0)

    def test_freeze_frame_data_overwrite_removes_stale_file(self):
        game = get_game(
            event_data_loc="tests/test_data/statsbomb_event_test.json",
            event_match_loc="tests/test_data/statsbomb_match_test.json",
            event_lineup_loc="tests/test_data/statsbomb_lineup_test.json",
            event_data_provider="statsbomb",
            event_360_loc="tests/test_data/statsbomb_360_test.json",
        )
        with tempfile.TemporaryDirectory() as path:
            game.save_game(name="game", path=path, verbose=False)
            game.freeze_frame_data = FreezeFrameData()
            game.save_game(name="game", path=path, verbose=False, allow_overwrite=True)
            self.assertFalse(
                os.path.exists(os.path.join(path, "game", "freeze_frame_data.parquet"))
            )
            saved_game = get_saved_game(name="game", path=path)
        self.assertEqual(len(saved_game.freeze_frame_data.columns), 0)
        self.assertEqual(saved_game, game)

    def test_empty_freeze_frame_data_round_trip(self):
        # a 360 file without frames of the events gives an empty, typed frame
        with tempfile.TemporaryDirectory() as path:
            three_sixty_loc = os.path.join(path, "three_sixty.json")
            with open(three_sixty_loc, "w") as f:
                json.dump([], f)
            game = get_game(
                event_data_loc="tests/test_data/statsbomb_event_test.json",
                event_match_loc="tests/test_data/statsbomb_match_test.json",
                event_lineup_loc="tests/test_data/statsbomb_lineup_test.json",
                event_data_provider="statsbomb",
                event_360_loc=three_sixty_loc,
            )
            self.assertEqual(game.freeze_frame_data.shape, (0, 47))
            game.save_game(name="game", path=path, verbose=False)
            saved_game = get_saved_game(name="game", path=path)

        self.assertEqual(saved_game, game)
        self.assertEqual(saved_game.freeze_frame_data.index.name, "event_id")
        self.assertListEqual(
            saved_game.freeze_frame_data.columns.to_list(),
            game.freeze_frame_data.columns.to_list(),
        )

    def test_freeze_frame_data_without_visible_area_round_trip(self):
        game = self._get_ma_game()
        game.freeze_frame_data = FreezeFrameData(
            {"ball_x": [1.0, np.nan], "home_u1_x": [2.0, 3.0]},
            index=pd.Index([0, 1], name="event_id"),
        )
        saved_game = self._assert_round_trip(game)
        assert_frame_equal(saved_game.freeze_frame_data, game.freeze_frame_data)

    def test_opta_ma_round_trip(self):
        self._assert_round_trip(self._get_ma_game())

    def test_statsperform_ma_round_trip(self):
        self._assert_round_trip(self._get_ma_game("statsperform"))

    def test_mixed_identifiers_round_trip(self):
        game = self._get_ma_game()
        values = ["00123", "-999", MISSING_INT, None, np.int64(42), "42"]
        game.event_data.loc[game.event_data.index[:6], "player_id"] = values
        game.pass_extras["receiver_player_id"] = game.pass_extras[
            "receiver_player_id"
        ].astype(object)
        game.pass_extras.loc[game.pass_extras.index[:2], "receiver_player_id"] = (
            pd.Series(["hplayermaid01", MISSING_INT], dtype=object)
        )
        self.assertEqual(game.pass_events["receiver_player_id"].iloc[0], "hplayermaid01")
        self._assert_round_trip(game)

    def test_pandas_score_round_trip(self):
        game = self._get_ma_game()
        # Scores selected from a pandas match summary are NumPy integers.
        home_score = pd.Series([game.home_score]).iloc[0]
        game = replace(game, home_score=home_score)
        self._assert_round_trip(game)

    def test_numpy_integer_metadata_round_trip(self):
        for dtype in (np.int32, np.int64, np.uint64):
            with self.subTest(dtype=dtype):
                game = get_game(
                    event_data_loc="tests/test_data/f24_test.xml",
                    event_metadata_loc="tests/test_data/f7_test.xml",
                    event_data_provider="opta",
                )
                game = replace(
                    game,
                    home_team_id=dtype(game.home_team_id),
                    away_team_id=dtype(game.away_team_id),
                    home_score=dtype(game.home_score),
                    away_score=dtype(game.away_score),
                )
                loaded = self._assert_round_trip(game)
                for name in ("home_team_id", "away_team_id", "home_score", "away_score"):
                    self.assertEqual(getattr(loaded, name), int(getattr(game, name)))
                    self.assertIs(type(getattr(loaded, name)), int)

    def test_numpy_floating_metadata_round_trip(self):
        for dtype in (np.float16, np.float32, np.float64):
            for container in (list, tuple):
                with self.subTest(dtype=dtype, container=container):
                    game = replace(
                        self._get_ma_game(),
                        pitch_dimensions=container([dtype(105.1), dtype(68.1)]),
                    )
                    loaded = self._assert_round_trip(game)
                    self.assertEqual(
                        loaded.pitch_dimensions,
                        [float(x) for x in game.pitch_dimensions],
                    )

    def test_numpy_frame_rate_round_trip(self):
        for frame_rate in (np.int64(25), np.float32(29.97)):
            with self.subTest(frame_rate=frame_rate):
                game = self._get_ma_game()
                game = replace(
                    game,
                    tracking_data=TrackingData(
                        game.tracking_data,
                        provider=game.tracking_data.provider,
                        frame_rate=frame_rate,
                    ),
                )
                loaded = self._assert_round_trip(game)
                self.assertEqual(loaded.frame_rate, frame_rate)

    def test_numpy_missing_score_round_trip(self):
        game = replace(
            self._get_ma_game(), home_score=np.float32(np.nan), away_score=None
        )
        self._assert_round_trip(game)

    def test_metadata_encoder_rejects_unsupported_values(self):
        for value in (object(), np.array([1, 2])):
            with self.subTest(value_type=type(value).__name__):
                with self.assertRaisesRegex(TypeError, "is not JSON serializable"):
                    json.dumps({"value": value}, default=_serialize_numpy_number)

    def test_saved_game_without_spadl_columns(self):
        game = self._get_ma_game()

        with tempfile.TemporaryDirectory() as path:
            game.save_game(name="game", path=path, verbose=False)
            # games saved before the SPADL columns were introduced lack them
            event_data_path = os.path.join(path, "game", "event_data.parquet")
            pd.read_parquet(event_data_path).drop(columns=SPADL_COLUMNS).to_parquet(
                event_data_path
            )

            saved_game = get_saved_game(name="game", path=path)

        for col in SPADL_COLUMNS:
            self.assertIn(col, saved_game.event_data.columns)
        self.assertTrue(saved_game.event_data["action_result"].isna().all())
        self.assertTrue(saved_game.event_data["action_bodypart"].isna().all())

        # a coarse action type is derived from the databallpy event
        databallpy_events = game.event_data["databallpy_event"]
        action_types = saved_game.event_data["action_type"]
        expected = databallpy_events.map(
            {"pass": "pass", "shot": "shot", "dribble": "take_on", "tackle": "tackle"}
        )
        self.assertTrue(expected.notna().any())
        self.assertTrue((action_types[expected.notna()] == expected.dropna()).all())
        self.assertTrue(action_types[expected.isna()].isna().all())

    def test_saved_game_without_encoding_metadata(self):
        game = self._get_ma_game()
        values = ["00123", "-999", MISSING_INT, None, np.int64(42), "42"]
        game.event_data.loc[game.event_data.index[:6], "player_id"] = values

        with tempfile.TemporaryDirectory() as path:
            game.save_game(name="game", path=path, verbose=False)
            metadata_path = os.path.join(path, "game", "metadata.json")
            with open(metadata_path) as file:
                metadata = json.load(file)
            # the player_id column must actually have been json-encoded,
            # otherwise dropping the key below would not exercise the
            # fallback decode-skip path at all.
            self.assertEqual(
                metadata["json_encoded_columns"]["event_data"], ["player_id"]
            )
            metadata.pop("json_encoded_columns", None)
            with open(metadata_path, "w") as file:
                json.dump(metadata, file)

            saved_game = get_saved_game(name="game", path=path)

        # without the encoding metadata, get_saved_game has no way of knowing
        # player_id needs decoding, so it is left as raw json strings
        decoded = _decode_json_column(saved_game.event_data["player_id"])
        assert_series_equal(decoded, game.event_data["player_id"], check_names=False)
