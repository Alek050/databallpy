"""Script to create the saved games that are used in the documentation.

The games only have the first six minutes, since the documentation is built with every
change and a full game is too large for that. Run this script again when the data
structure of a Game changes:

    python docs/saved_games/create_saved_games.py [directory for the raw files]

The raw files (about 420 MB) are only downloaded if they are not in the directory yet.

- ``not_synced_game`` and ``synced_game``: 1. FC Köln - FC Bayern München, an open game
  of the DFL: Bassek, M., Rein, R., Weber, H., & Memmert, D. (2025). An integrated
  dataset of spatiotemporal and event data in elite soccer. Scientific Data, 12.
  https://doi.org/10.1038/s41597-025-04505-y (CC-BY 4.0). The data is changed: only the
  first six minutes are used, and the tracking data of ``synced_game`` is filtered.
- ``open_metrica``: the open game of Metrica Sports,
  https://github.com/metrica-sports/sample-data
"""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from databallpy import Game, get_game, get_open_game
from databallpy.data_parsers.sportec_metadata_parser import _get_sportec_open_data_url

SAVED_GAMES_DIR = Path(__file__).parent
DFL_GAME_ID = "J03WMX"
N_MINUTES = 6


def select_first_minutes(game: Game) -> Game:
    """Function to only keep the first minutes of the tracking and event data.

    Args:
        game (Game): the game to select the data of

    Returns:
        Game: the game with only the first minutes
    """
    n_frames = int(N_MINUTES * 60 * game.tracking_data.frame_rate)
    game.tracking_data = game.tracking_data.iloc[:n_frames].reset_index(drop=True)
    last_datetime = game.tracking_data["datetime"].iloc[-1]
    game.event_data = game.event_data[
        game.event_data["datetime"] <= last_datetime
    ].reset_index(drop=True)
    for name in ["shot_extras", "pass_extras", "dribble_extras"]:
        extras = getattr(game, name)
        if "event_id" in extras.columns:
            is_selected = extras["event_id"].isin(game.event_data["event_id"])
            setattr(game, name, extras[is_selected].reset_index(drop=True))
    return game


def save_game(game: Game, name: str):
    """Function to save a game, without leaving files of the previous version behind.

    Args:
        game (Game): the game to save
        name (str): the name of the saved game
    """
    shutil.rmtree(SAVED_GAMES_DIR / name, ignore_errors=True)
    game.save_game(name, str(SAVED_GAMES_DIR))


def create_dfl_games(raw_dir: Path):
    """Function to create not_synced_game and synced_game.

    Args:
        raw_dir (Path): the directory with the raw files, missing files are downloaded
    """
    locations = {}
    for data_type in ["metadata", "event_data", "tracking_data"]:
        locations[data_type] = raw_dir / f"{data_type}.xml"
        if locations[data_type].exists():
            continue
        url = _get_sportec_open_data_url(DFL_GAME_ID, data_type)
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(locations[data_type], "wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    file.write(chunk)

    game = get_game(
        tracking_data_loc=str(locations["tracking_data"]),
        tracking_metadata_loc=str(locations["metadata"]),
        tracking_data_provider="sportec",
        event_data_loc=str(locations["event_data"]),
        event_metadata_loc=str(locations["metadata"]),
        event_data_provider="sportec",
        # the DFL games are recorded with 25 Hz, the first frame is number 10000
        frames=(10_000, 10_000 + N_MINUTES * 60 * 25 - 1),
    )
    game = select_first_minutes(game)
    save_game(game, "not_synced_game")

    columns = game.get_column_ids() + ["ball"]
    game.tracking_data.filter_tracking_data(columns)
    game.tracking_data.add_velocity(columns)
    game.tracking_data.add_acceleration(columns)
    game.synchronise_tracking_and_event_data()
    save_game(game, "synced_game")


def create_metrica_game():
    """Function to create open_metrica."""
    game = get_open_game(provider="metrica", use_cache=False)
    game = select_first_minutes(game)
    add_dangerous_accessible_space(game)
    save_game(game, "open_metrica")


def add_dangerous_accessible_space(
    game: Game, last_index: int = 1300, n_parts: int = 20
):
    """Function to add the dangerous accessible space to the first frames of a game.
    This takes too much time and memory to do when the documentation is built.

    Args:
        game (Game): the game to add the dangerous accessible space to
        last_index (int): the last index to calculate it for. Defaults to 1300.
        n_parts (int): the number of parts to split the calculation in, to limit the
            memory that is used. Defaults to 20.
    """
    columns = list(game.tracking_data.columns)
    game.synchronise_tracking_and_event_data()
    game.tracking_data.add_velocity(
        game.get_column_ids() + ["ball"], filter_type="savitzky_golay"
    )
    game.tracking_data.add_individual_player_possession()
    game.tracking_data.add_team_possession(
        game.event_data, game.home_team_id, allow_overwrite=True
    )

    has_possession = game.tracking_data["player_possession"].notna()
    indexes = game.tracking_data.index[
        has_possession & (game.tracking_data.index <= last_index)
    ]
    values = pd.Series(np.nan, index=game.tracking_data.index)
    for part in range(n_parts):
        # use frames of the whole selection in every part, since the playing direction
        # is based on the average location of the players in the part
        mask = game.tracking_data.index.isin(indexes[part::n_parts])
        game.tracking_data.add_dangerous_accessible_space(mask, use_progress_bar=False)
        values[mask] = game.tracking_data.pop("dangerous_accessible_space")[mask]
    game.tracking_data["dangerous_accessible_space"] = values

    new_columns = [
        "databallpy_event",
        "action_type",
        "event_id",
        "sync_certainty",
        "player_possession",
        "dangerous_accessible_space",
    ]
    velocity_columns = [
        column
        for column in game.tracking_data.columns
        if column not in columns + new_columns
    ]
    game.tracking_data = game.tracking_data.drop(columns=velocity_columns)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp_dir:
        raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(temp_dir)
        create_dfl_games(raw_dir)
    create_metrica_game()
