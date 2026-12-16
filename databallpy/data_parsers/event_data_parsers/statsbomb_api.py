import json
import os
import sys
import warnings
from pathlib import Path
from types import ModuleType

import numpy as np

from databallpy.data_parsers.event_data_parsers.statsbomb_open_data import (
    _save_game_files,
)
from databallpy.utils.logging import create_logger
from databallpy.utils.warnings import DataBallPyWarning

LOGGER = create_logger(__name__)


def download_statsbomb_api_game(
    game_id: int,
    competition_id: int,
    season_id: int,
    directory: Path,
    credentials: dict[str, str] | None = None,
) -> dict[str, str]:
    """Function to download the files of one match with the StatsBomb API, using the
    statsbombpy package.

    Args:
        game_id (int): the StatsBomb id of the match
        competition_id (int): the StatsBomb id of the competition of the match
        season_id (int): the StatsBomb id of the season of the match
        directory (Path): the directory to store the files in
        credentials (dict[str, str], optional): the credentials of the StatsBomb API,
            with the keys "user" and "passwd". Defaults to None, which uses the
            environment variables ``SB_USERNAME`` and ``SB_PASSWORD``. Without
            credentials, only the open data of StatsBomb is available.

    Raises:
        ImportError: if statsbombpy is not installed
        TypeError: if one of the ids is not an integer
        ValueError: if the credentials are incomplete or if the match, its lineups or
            its events are not available

    Returns:
        dict[str, str]: the locations of the files, with the names of the arguments
            of ``get_game()`` as keys. ``event_360_loc`` is only included when the
            match has 360 data.
    """
    for name, value in [
        ("event_game_id", game_id),
        ("event_competition_id", competition_id),
        ("event_season_id", season_id),
    ]:
        if not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer, not a {type(value)}")
    credentials = _get_credentials(credentials)
    sb = _import_statsbombpy()

    matches = sb.matches(competition_id, season_id, fmt="dict", creds=credentials)
    if game_id not in matches:
        raise ValueError(
            f"Game {game_id} is not found in competition {competition_id} and season "
            f"{season_id} of the StatsBomb API. Check the ids, the credentials, and "
            "whether your StatsBomb account has access to this competition."
        )
    match = matches[game_id]
    files = {
        # the parser expects a list with only the match that is loaded
        "event_match_loc": [match],
        "event_lineup_loc": list(
            sb.lineups(game_id, fmt="dict", creds=credentials).values()
        ),
        "event_data_loc": list(
            sb.events(game_id, fmt="dict", creds=credentials).values()
        ),
    }
    if any(len(content) == 0 for content in files.values()):
        raise ValueError(
            f"The StatsBomb API has no lineups or events of game {game_id} for your "
            "account."
        )

    if match.get("match_status_360") == "available":
        frames = sb.frames(game_id, fmt="dict", creds=credentials)
        if len(frames) > 0:
            files["event_360_loc"] = frames
        else:
            message = (
                f"The StatsBomb API gave no 360 data of game {game_id}, the game is "
                "loaded without freeze frames. Your StatsBomb account may not have "
                "access to 360 data."
            )
            LOGGER.warning(message)
            warnings.warn(message=message, category=DataBallPyWarning)

    return _save_game_files(
        {name: json.dumps(content).encode("utf-8") for name, content in files.items()},
        directory,
    )


def _get_credentials(credentials: dict[str, str] | None) -> dict[str, str | None]:
    """Function to check the credentials of the StatsBomb API, or get them from the
    environment variables if they are not given.

    Args:
        credentials (dict[str, str] | None): the credentials given by the user

    Returns:
        dict[str, str | None]: the credentials with the keys "user" and "passwd"
    """
    if credentials is None:
        return {
            "user": os.environ.get("SB_USERNAME"),
            "passwd": os.environ.get("SB_PASSWORD"),
        }
    # the values are not shown in the errors, since they are secret
    if not isinstance(credentials, dict):
        raise TypeError(f"event_credentials must be a dict, not a {type(credentials)}")
    if not credentials.get("user") or not credentials.get("passwd"):
        raise ValueError(
            "event_credentials must have a value for both 'user' and 'passwd'"
        )
    return credentials


def _import_statsbombpy() -> ModuleType:
    """Function to import statsbombpy. Importing statsbombpy 1.22.0 makes all requests
    of the Python process, also those of other packages, go through a cache on disk.
    That cache is turned off again, unless the user imported statsbombpy before.

    Returns:
        ModuleType: the sb module of statsbombpy
    """
    is_imported_by_user = "statsbombpy.sb" in sys.modules
    try:
        from statsbombpy import sb
    except ImportError:
        raise ImportError(
            "Seems like you don't have statsbombpy installed. Please install it using:"
            " pip install 'databallpy[statsbombpy]'"
        )
    if not is_imported_by_user:
        from requests_cache import uninstall_cache

        uninstall_cache()
    return sb
