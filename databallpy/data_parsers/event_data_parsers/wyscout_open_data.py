import io
import json
import os
import zipfile
from pathlib import Path

import pandas as pd
import requests

from databallpy.data_parsers.event_data_parsers.wyscout_parser import (
    _fix_text,
    _get_score,
)
from databallpy.utils.logging import create_logger
from databallpy.utils.utils import resolve_cache_dir

LOGGER = create_logger(__name__)

# The open data of Wyscout (Pappalardo et al., 2019) is published on figshare. The
# repository below has the same data, with a file per match in the format of the
# Wyscout API (version 2).
WYSCOUT_OPEN_DATA_URL = (
    "https://raw.githubusercontent.com/koenvo/wyscout-soccer-match-event-dataset/main"
)

COMPETITIONS = {
    "England": ("Premier League", "2017/2018"),
    "France": ("Ligue 1", "2017/2018"),
    "Germany": ("Bundesliga", "2017/2018"),
    "Italy": ("Serie A", "2017/2018"),
    "Spain": ("La Liga", "2017/2018"),
    "World_Cup": ("World Cup", "2018"),
    "European_Championship": ("European Championship", "2016"),
}


def get_wyscout_open_match_ids(use_cache: bool = True) -> pd.DataFrame:
    """Function to get an overview of all matches in the open data of Wyscout
    (Pappalardo et al., 2019): the 2017/2018 season of the Premier League, Ligue 1,
    Bundesliga, Serie A and La Liga, the 2018 World Cup and the 2016 European
    Championship. Use the ``game_id`` of a match to load it with
    ``get_open_game(provider="wyscout", game_id=game_id)``.

    Args:
        use_cache (bool, optional): whether to use the cached overview if available.
            Defaults to True.

    Returns:
        pd.DataFrame: one row per match, with the columns game_id, competition,
            season, date, home_team, away_team, home_score and away_score.

    Note:
        The open data of Wyscout is released under the CC BY 4.0 licence. When you
        publish or share work that is based on this data, cite Pappalardo et al.
        (2019), "A public data set of spatio-temporal match events in soccer
        competitions", Scientific Data 6, 236,
        https://doi.org/10.1038/s41597-019-0247-7.
    """
    if not isinstance(use_cache, bool):
        raise TypeError(f"use_cache must be a bool, not a {type(use_cache)}")

    cache_loc = _get_cache_dir() / "open_match_ids.parquet"
    if use_cache and cache_loc.is_file():
        return pd.read_parquet(cache_loc)

    rows = []
    for file_name, matches in _get_open_matches(use_cache).items():
        competition, season = COMPETITIONS[file_name]
        for match in matches:
            sides = {
                team_data["side"]: team_data for team_data in match["teamsData"].values()
            }
            teams = match["label"].rsplit(", ", 1)[0].split(" - ")
            rows.append(
                {
                    "game_id": match["wyId"],
                    "competition": competition,
                    "season": season,
                    "date": match["dateutc"],
                    "home_team": _fix_text(teams[0]),
                    "away_team": _fix_text(teams[-1]),
                    "home_score": _get_score(sides["home"], match),
                    "away_score": _get_score(sides["away"], match),
                }
            )
    overview = pd.DataFrame(rows)
    overview["date"] = pd.to_datetime(overview["date"]).astype("datetime64[ns]")
    overview = overview.sort_values(
        ["competition", "date", "game_id"], ignore_index=True
    )
    overview.to_parquet(cache_loc)
    return overview


def download_wyscout_open_game(game_id: int, directory: Path) -> dict[str, str]:
    """Function to download the files of one match of the open data of Wyscout.

    Args:
        game_id (int): the id of the match, see ``get_wyscout_open_match_ids()``
        directory (Path): the directory to store the files in

    Raises:
        ValueError: if the match is not in the open data of Wyscout

    Returns:
        dict[str, str]: the locations of the files, with the names of the arguments
            of ``get_game()`` as keys.
    """
    match = next(
        (
            match
            for matches in _get_open_matches().values()
            for match in matches
            if match["wyId"] == game_id
        ),
        None,
    )
    if match is None:
        raise ValueError(
            f"Game id {game_id} is not in the open data of Wyscout, see "
            "`databallpy.get_wyscout_open_match_ids()` for all options."
        )

    locations = {
        "event_data_loc": directory / "event_data_loc.json",
        "event_match_loc": directory / "event_match_loc.json",
    }
    locations["event_data_loc"].write_bytes(
        _download_wyscout_open_file(f"processed-v2/files/{game_id}.json")
    )
    locations["event_match_loc"].write_text(json.dumps(match), encoding="utf-8")
    return {name: str(location) for name, location in locations.items()}


def _get_cache_dir() -> Path:
    """Function to get the directory where the open data of Wyscout is cached."""
    cache_dir = resolve_cache_dir(os.getenv("DATABALLPY_CACHE_DIR")) / "Wyscout"
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _get_open_matches(use_cache: bool = True) -> dict[str, list[dict]]:
    """Function to get the information of all matches of the open data of Wyscout,
    from the zip file with the matches per competition. The zip file is cached.

    Args:
        use_cache (bool, optional): whether to use the cached zip file if available.
            Defaults to True.

    Returns:
        dict[str, list[dict]]: the matches per competition, with the name of the
            competition in the file name (e.g. "England") as key
    """
    zip_loc = _get_cache_dir() / "matches.zip"
    if not use_cache or not zip_loc.is_file():
        LOGGER.info("Downloading the overview of the Wyscout open data")
        zip_loc.write_bytes(_download_wyscout_open_file("raw_data/matches.zip"))

    matches = {}
    with zipfile.ZipFile(io.BytesIO(zip_loc.read_bytes())) as zip_file:
        for file_name in COMPETITIONS:
            matches[file_name] = json.loads(
                zip_file.read(f"matches_{file_name}.json").decode("utf-8")
            )
    return matches


def _download_wyscout_open_file(path: str) -> bytes:
    """Function to download a file of the open data of Wyscout.

    Args:
        path (str): the path of the file in the repository with the open data

    Returns:
        bytes: the content of the file
    """
    response = requests.get(f"{WYSCOUT_OPEN_DATA_URL}/{path}", timeout=60)
    response.raise_for_status()
    return response.content
