import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from databallpy.utils.logging import create_logger
from databallpy.utils.utils import resolve_cache_dir

LOGGER = create_logger(__name__)

STATSBOMB_OPEN_DATA_URL = "https://raw.githubusercontent.com/hudl/open-data/master/data"


def get_statsbomb_open_match_ids(use_cache: bool = True) -> pd.DataFrame:
    """Function to get an overview of all matches in the open data of StatsBomb. Use
    the ``game_id`` of a match to load it with
    ``get_open_game(provider="statsbomb", game_id=game_id)``.

    Args:
        use_cache (bool, optional): whether to use the cached overview if available.
            Set to False to also get the matches that StatsBomb added after the
            overview was cached. Defaults to True.

    Returns:
        pd.DataFrame: one row per match, with the columns game_id, competition,
            season, date, home_team, away_team, home_score, away_score, has_360,
            competition_id and season_id.

    Note:
        This data is not covered by the license of databallpy. The terms of StatsBomb do
        not allow commercial use of the data or of analyses based on it, and require you
        to name StatsBomb as the data source and to use their logo when you publish or
        share your work, see https://github.com/hudl/open-data.
    """
    if not isinstance(use_cache, bool):
        raise TypeError(f"use_cache must be a bool, not a {type(use_cache)}")

    cache_dir = resolve_cache_dir(os.getenv("DATABALLPY_CACHE_DIR")) / "StatsBomb"
    cache_loc = cache_dir / "open_match_ids.parquet"
    if use_cache and cache_loc.is_file():
        return pd.read_parquet(cache_loc)

    LOGGER.info("Downloading the overview of the StatsBomb open data")
    seasons = json.loads(_download_statsbomb_open_file("competitions.json"))
    paths = [
        f"matches/{season['competition_id']}/{season['season_id']}.json"
        for season in seasons
    ]
    with ThreadPoolExecutor(max_workers=8) as executor:
        files = list(executor.map(_download_statsbomb_open_file, paths))

    matches = pd.DataFrame(
        [
            {
                "game_id": match["match_id"],
                "competition": match["competition"]["competition_name"],
                "season": match["season"]["season_name"],
                "date": match["match_date"],
                "home_team": match["home_team"]["home_team_name"],
                "away_team": match["away_team"]["away_team_name"],
                "home_score": match["home_score"],
                "away_score": match["away_score"],
                "has_360": match["match_status_360"] == "available",
                "competition_id": match["competition"]["competition_id"],
                "season_id": match["season"]["season_id"],
            }
            for file in files
            for match in json.loads(file)
        ]
    )
    matches["date"] = pd.to_datetime(matches["date"]).astype("datetime64[ns]")
    matches = matches.sort_values(["competition", "date", "game_id"], ignore_index=True)

    os.makedirs(cache_dir, exist_ok=True)
    matches.to_parquet(cache_loc)
    return matches


def download_statsbomb_open_game(game_id: int, directory: Path) -> dict[str, str]:
    """Function to download the files of one match of the open data of StatsBomb.

    Args:
        game_id (int): the id of the match, see ``get_statsbomb_open_match_ids()``
        directory (Path): the directory to store the files in

    Raises:
        ValueError: if the match is not in the open data of StatsBomb

    Returns:
        dict[str, str]: the locations of the files, with the names of the arguments
            of ``get_game()`` as keys. ``event_360_loc`` is only included when the
            match has 360 data.
    """
    matches = get_statsbomb_open_match_ids()
    if game_id not in matches["game_id"].values:
        # the match can be added to the open data after the overview was cached
        matches = get_statsbomb_open_match_ids(use_cache=False)
    if game_id not in matches["game_id"].values:
        raise ValueError(
            f"Game id {game_id} is not in the open data of StatsBomb, see "
            "`databallpy.get_statsbomb_open_match_ids()` for all options."
        )
    match = matches[matches["game_id"] == game_id].iloc[0]

    season_matches = json.loads(
        _download_statsbomb_open_file(
            f"matches/{match['competition_id']}/{match['season_id']}.json"
        )
    )
    files = {
        # the parser expects a list with only the match that is loaded
        "event_match_loc": json.dumps(
            [info for info in season_matches if info["match_id"] == game_id]
        ).encode("utf-8"),
        "event_data_loc": _download_statsbomb_open_file(f"events/{game_id}.json"),
        "event_lineup_loc": _download_statsbomb_open_file(f"lineups/{game_id}.json"),
    }
    if match["has_360"]:
        files["event_360_loc"] = _download_statsbomb_open_file(
            f"three-sixty/{game_id}.json"
        )

    return _save_game_files(files, directory)


def _save_game_files(files: dict[str, bytes], directory: Path) -> dict[str, str]:
    """Function to save the files of a match, so they can be loaded with get_game().

    Args:
        files (dict[str, bytes]): the content of the files, with the names of the
            arguments of get_game() as keys
        directory (Path): the directory to save the files in

    Returns:
        dict[str, str]: the location of every file
    """
    locations = {}
    for name, content in files.items():
        location = directory / f"{name}.json"
        location.write_bytes(content)
        locations[name] = str(location)
    return locations


def _download_statsbomb_open_file(path: str) -> bytes:
    """Function to download a file of the open data of StatsBomb.

    Args:
        path (str): the path of the file within the data folder of the open data

    Returns:
        bytes: the content of the file
    """
    response = requests.get(f"{STATSBOMB_OPEN_DATA_URL}/{path}", timeout=60)
    response.raise_for_status()
    return response.content
