import json
import os
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

from databallpy.data_parsers.event_data_parsers.utils import _add_spadl_columns
from databallpy.data_parsers.metadata import Metadata
from databallpy.schemas.freeze_frame_data import FreezeFrameData
from databallpy.utils.constants import MISSING_INT
from databallpy.utils.event_extras import create_all_event_extras
from databallpy.utils.logging import create_logger
from databallpy.utils.warnings import DataBallPyWarning

LOGGER = create_logger(__name__)

POSSESSION_TYPE_MAPPING = {
    "Corner": "corner_kick",
    "Free Kick": "free_kick",
    "Open Play": "open_play",
    "Penalty": "penalty",
    "Kick Off": "kick_off",
    "Recovery": "unspecified",
    "Throw-in": "throw_in",
    "Interception": "unspecified",
    "Goal Kick": "goal_kick",
}

SET_PIECE_TYPE_MAPPING = {
    "Corner": "corner_kick",
    "Free Kick": "free_kick",
    "Open Play": "no_set_piece",
    "Penalty": "penalty",
    "Kick Off": "kick_off",
    "Throw-in": "throw_in",
    "Goal Kick": "goal_kick",
    "Recovery": "no_set_piece",
    "Interception": "no_set_piece",
}

BODY_PART_MAPPING = {
    "Head": "head",
    "Left Foot": "left_foot",
    "Right Foot": "right_foot",
    "Keeper Arm": "other",
    "Drop Kick": "other",
    "No Touch": "other",
    "Other": "other",
}

SPADL_KEEPER_SAVES = [
    "Shot Saved",
    "Shot Saved Off Target",
    "Shot Saved to Post",
    "Penalty Saved",
    "Penalty Saved to Post",
    "Saved to Post",
    "Smother",
]

# the minute at which every period starts, the minutes of the events continue over the
# periods
PERIOD_START_MINUTES = {1: 0, 2: 45, 3: 90, 4: 105, 5: 120}

# number of anonymous columns per team in the freeze frame data
N_ANONYMOUS_PLAYERS = 11
# the largest distance in meters between the actor in a freeze frame and the start
# location of the event for which the actor is at the location of the event
MAX_ACTOR_DISTANCE = 1.0
# the largest time difference in seconds between a 360 frame that is a copy of the
# frame of an opponent's event and that event
MAX_COPY_TIME_DIFFERENCE = 2.0


def load_statsbomb_event_data(
    events_loc: str,
    match_loc: str,
    lineup_loc: str,
    pitch_dimensions: tuple = (105.0, 68.0),
) -> tuple[pd.DataFrame, Metadata, dict]:
    """This function retrieves the metadata and event data of a specific game. The x
    and y coordinates provided have been scaled to the dimensions of the pitch, with
    (0, 0) being the center. Additionally, the coordinates have been standardized so
    that the home team is represented as playing from left to right for the entire
    game, and the away team is represented as playing from right to left.

    Args:
        events_loc (str): location of the event.json file.
        match_loc (str): location of the game.json file.
        lineup_loc (str): location of the lineup.json file.
        pitch_dimensions (tuple, optional): the length and width of the pitch. Input
            should be in yards (as this is statsbomb standard (120, 80)) and is
            recalculated to meters in this function. Defaults to (105.0, 68.0)

    Returns:
        Tuple[pd.DataFrame, Metadata, dict]: the event data of the game, the metadata,
        and the extra information of the shot, pass and dribble events.
    """
    LOGGER.info(f"Loading Statsbomb event data: events_loc: {events_loc}")
    _check_input_values(loc=events_loc, str_type="events_loc")
    _check_input_values(loc=match_loc, str_type="match_loc")
    _check_input_values(loc=lineup_loc, str_type="lineup_loc")

    if not isinstance(pitch_dimensions, (tuple, list)) or len(pitch_dimensions) != 2:
        LOGGER.error(
            f"Invalid pitch_dimensions: {pitch_dimensions}. Must be a tuple of length 2."
        )
        raise ValueError(
            f"Invalid pitch_dimensions: {pitch_dimensions}. Must be a tuple of length 2."
        )

    # Load the metadata
    metadata = _load_metadata(match_loc, lineup_loc, pitch_dimensions)
    LOGGER.info("Successfully loaded Statsbomb metadata.")
    # Load the event data
    event_data, databallpy_events, metadata = _load_event_data(
        events_loc, metadata, pitch_dimensions
    )

    LOGGER.info("Successfully loaded Statsbomb event data and databallpy events.")
    return event_data, metadata, databallpy_events


def load_statsbomb_360_data(
    three_sixty_loc: str,
    lineup_loc: str,
    event_data: pd.DataFrame,
    metadata: Metadata,
    pitch_dimensions: tuple | None = None,
) -> FreezeFrameData:
    """This function loads the StatsBomb 360 freeze frames of a game. Every freeze
    frame is linked to the event in the event data with the same StatsBomb event id
    (the ``original_event_id``), so the event data should be loaded first with
    ``load_statsbomb_event_data()``. Events without a freeze frame are not in the
    output. Freeze frames of events that are not in the event data are ignored, with
    one warning that says how many frames could not be matched.

    The locations are converted like the event data: in meters, with (0, 0) being the
    center of the pitch and the home team playing from left to right. The goalkeepers
    are found with the positions in the lineup file. See ``FreezeFrameData`` for an
    explanation of the columns.

    StatsBomb gives the 360 locations from the view of the team of the event, but
    some frames are a copy of the frame of an event of the opponent, rotated 180
    degrees. These frames are recognised because the actor is not at the location of
    the event, while the frame of an opponent's event, with its actor at the location
    of that event, has exactly the same locations. When the ``teammate`` flags are the
    inverse of those of the opponent's frame, only the locations are mirrored. When
    the flags are the same, the frame is used as the frame of the opponent's event:
    the locations are mirrored, the teams are swapped and the actor is the player of
    the opponent's event. Other frames are used as they are.

    Args:
        three_sixty_loc (str): location of the 360 .json file.
        lineup_loc (str): location of the lineup.json file.
        event_data (pd.DataFrame): the event data of the game, as loaded with
            ``load_statsbomb_event_data()``.
        metadata (Metadata): the metadata of the game.
        pitch_dimensions (tuple, optional): the length and width of the pitch in
            meters, should be the same as the pitch dimensions of the event data.
            Defaults to the pitch dimensions of the metadata.

    Returns:
        FreezeFrameData: the freeze frames of the game, indexed by event_id.
    """
    LOGGER.info(f"Loading Statsbomb 360 data: three_sixty_loc: {three_sixty_loc}")
    _check_input_values(loc=three_sixty_loc, str_type="three_sixty_loc")
    _check_input_values(loc=lineup_loc, str_type="lineup_loc")
    if pitch_dimensions is None:
        pitch_dimensions = metadata.pitch_dimensions

    with open(three_sixty_loc, "r", encoding="utf-8") as f:
        frames_json = json.load(f)
    # the double shirt numbers are already reported when loading the event data
    lineup_json, _ = _load_lineups(lineup_loc)

    freeze_frame_data = _get_freeze_frame_data(
        frames_json,
        _get_keeper_spells(lineup_json),
        event_data,
        metadata,
        pitch_dimensions,
    )
    LOGGER.info("Successfully loaded Statsbomb 360 data.")
    return freeze_frame_data


def _get_keeper_spells(lineup_json: list) -> list[tuple]:
    """Function to get the periods in which players played as goalkeeper.

    Args:
        lineup_json (list): the content of the lineup.json file

    Returns:
        list[tuple]: for every goalkeeper spell the team id, the jersey number, and
            the start and end of the spell as (period, seconds) tuples.
    """

    def clock_to_seconds(clock: str) -> int:
        minutes, seconds = clock.split(":")
        return int(minutes) * 60 + int(seconds)

    spells = []
    for team in lineup_json:
        for player in team["lineup"]:
            for position in player["positions"]:
                if position["position_id"] != 1:
                    continue
                start = (position["from_period"], clock_to_seconds(position["from"]))
                end = (
                    (np.inf, np.inf)
                    if position["to"] is None
                    else (position["to_period"], clock_to_seconds(position["to"]))
                )
                spells.append((team["team_id"], player["jersey_number"], start, end))
    return spells


def _three_sixty_locations_to_meters(
    locations: np.ndarray, pitch_dimensions: tuple, is_home: bool
) -> np.ndarray:
    """Function to convert StatsBomb 360 locations to meters with (0, 0) being the
    center of the pitch and the home team playing from left to right. The 360
    locations are not cell based, so no cell offset is used.

    Args:
        locations (np.ndarray): the locations in yards, shape (n, 2), seen from the
            team that plays from left to right.
        pitch_dimensions (tuple): the length and width of the pitch in meters.
        is_home (bool): whether the team that plays from left to right in the
            locations is the home team.

    Returns:
        np.ndarray: the locations in meters, shape (n, 2)
    """
    multiplier = np.array([pitch_dimensions[0] / 120.0, pitch_dimensions[1] / 80.0])
    meters = locations * multiplier - np.array(pitch_dimensions) / 2
    return meters * (np.array([1.0, -1.0]) if is_home else np.array([-1.0, 1.0]))


def _get_freeze_frame_data(
    frames_json: list,
    keeper_spells: list[tuple],
    event_data: pd.DataFrame,
    metadata: Metadata,
    pitch_dimensions: tuple,
) -> FreezeFrameData:
    """Function to put the StatsBomb 360 freeze frames in the wide format of the
    tracking data, with one row per event.

    Args:
        frames_json (list): the content of the 360 .json file
        keeper_spells (list[tuple]): the goalkeeper spells, see _get_keeper_spells()
        event_data (pd.DataFrame): the event data of the game
        metadata (Metadata): the metadata of the game
        pitch_dimensions (tuple): the length and width of the pitch in meters

    Returns:
        FreezeFrameData: the freeze frames of the game, indexed by event_id.
    """
    frames = {frame["event_uuid"]: frame for frame in frames_json}
    _warn_unmatched_frames(frames, event_data)
    events = event_data[event_data["original_event_id"].isin(frames.keys())]
    owners = _get_frame_owners(frames, events, metadata, pitch_dimensions)

    team_ids = {"home": metadata.home_team_id, "away": metadata.away_team_id}
    shirt_nums = {
        side: dict(zip(players["id"], players["shirt_num"]))
        for side, players in [
            ("home", metadata.home_players),
            ("away", metadata.away_players),
        ]
    }
    rows = {}
    n_events_too_many_players = 0
    for event in events.itertuples(index=False):
        owner, is_mirrored = owners[event.original_event_id]
        side = "home" if owner.team_id == metadata.home_team_id else "away"
        actor_shirt = shirt_nums[side].get(owner.player_id, MISSING_INT)
        event_time = (event.period_id, event.minutes * 60 + event.seconds)
        rows[event.event_id], has_too_many_players = _get_freeze_frame_row(
            frames[event.original_event_id],
            ball_location=(event.start_x, event.start_y),
            teammate_side=side,
            is_mirrored=is_mirrored,
            actor_column=None if actor_shirt == MISSING_INT else f"{side}_{actor_shirt}",
            keeper_columns=_get_keeper_columns(keeper_spells, team_ids, event_time),
            pitch_dimensions=pitch_dimensions,
        )
        n_events_too_many_players += has_too_many_players

    if n_events_too_many_players > 0:
        message = (
            f"The freeze frames of {n_events_too_many_players} events have more than "
            f"{N_ANONYMOUS_PLAYERS} unidentified players of a team, only the "
            f"{N_ANONYMOUS_PLAYERS} closest to the ball are kept."
        )
        LOGGER.warning(message)
        warnings.warn(message=message, category=DataBallPyWarning)

    columns = _get_freeze_frame_columns(rows)
    freeze_frame_data = pd.DataFrame(
        list(rows.values()),
        index=pd.Index(list(rows.keys()), name="event_id", dtype="int64"),
        columns=columns + ["visible_area"],
    )
    freeze_frame_data[columns] = freeze_frame_data[columns].astype("float64")
    freeze_frame_data["visible_area"] = freeze_frame_data["visible_area"].astype(object)
    return FreezeFrameData(freeze_frame_data.sort_index(), provider="statsbomb")


def _warn_unmatched_frames(frames: dict, event_data: pd.DataFrame) -> None:
    """Function to raise one warning for the freeze frames of events that are not in
    the event data, for instance when the 360 file is of another game.

    Args:
        frames (dict): the 360 frames by StatsBomb event id
        event_data (pd.DataFrame): the event data of the game
    """
    n_unmatched = len(frames.keys() - set(event_data["original_event_id"]))
    if n_unmatched == 0:
        return

    message = (
        f"{n_unmatched} of the {len(frames)} freeze frames in the 360 file could not "
        "be matched to an event in the event data and are ignored."
    )
    if n_unmatched == len(frames):
        message += " Is the 360 file of the same game as the event data?"
    LOGGER.warning(message)
    warnings.warn(message=message, category=DataBallPyWarning)


def _get_actor_distance(
    frame: dict, event: tuple, home_team_id: int, pitch_dimensions: tuple
) -> float:
    """Function to get the distance between the actor in a freeze frame and the start
    location of the event, with the locations seen from the team of the event.

    Args:
        frame (dict): the 360 frame of the event
        event (tuple): the event, a row of the event data
        home_team_id (int): the id of the home team
        pitch_dimensions (tuple): the length and width of the pitch in meters

    Returns:
        float: the distance in meters, NaN if the frame does not have exactly one
            actor or the event has no location.
    """
    actors = [player["location"] for player in frame["freeze_frame"] if player["actor"]]
    if len(actors) != 1:
        return np.nan
    actor_x, actor_y = _three_sixty_locations_to_meters(
        np.array(actors, dtype=float), pitch_dimensions, event.team_id == home_team_id
    )[0]
    return float(np.hypot(actor_x - event.start_x, actor_y - event.start_y))


def _get_frame_owners(
    frames: dict, events: pd.DataFrame, metadata: Metadata, pitch_dimensions: tuple
) -> dict[str, tuple[tuple, bool]]:
    """Function to correct the freeze frames that are a copy of the frame of an
    opponent's event, rotated 180 degrees. A frame is such a copy when its actor is
    not at the location of the event, and the frame of an opponent's event in the
    same period, at most MAX_COPY_TIME_DIFFERENCE seconds away and with its actor at
    the location of that event, has exactly the same locations.

    - When the ``teammate`` flags are the inverse of those in the opponent's frame,
      only the locations are seen from the opponent: the frame is mirrored.
    - When the ``teammate`` and ``actor`` flags are the same, the flags are of the
      opponent too: the frame belongs to the opponent's event and is not mirrored
      for that event.

    Opponent's frames with other flags are not used. With more than one opponent's
    frame, the nearest in time is used. Other frames, and frames of which the
    nearest opponent's frames disagree on the actor, belong to their own event and
    are not mirrored.

    Args:
        frames (dict): the 360 frames by StatsBomb event id
        events (pd.DataFrame): the events that have a freeze frame
        metadata (Metadata): the metadata of the game
        pitch_dimensions (tuple): the length and width of the pitch in meters

    Returns:
        dict[str, tuple[tuple, bool]]: for every StatsBomb event id the event that
            the frame belongs to, so the event of the ``teammate`` and ``actor``
            flags, and whether the locations are seen from the opponent of that event.
    """
    events_by_id = {
        event.original_event_id: event
        for event in events.drop_duplicates("original_event_id").itertuples(index=False)
    }
    distances = {
        event_id: _get_actor_distance(
            frames[event_id], event, metadata.home_team_id, pitch_dimensions
        )
        for event_id, event in events_by_id.items()
    }
    locations = {
        event_id: _get_frame_locations(frames[event_id]) for event_id in events_by_id
    }
    same_locations = defaultdict(list)
    for event_id, frame_locations in locations.items():
        same_locations[frame_locations].append(event_id)

    owners = {}
    n_mirrored, n_swapped = 0, 0
    for event_id, event in events_by_id.items():
        owners[event_id] = (event, False)
        if not distances[event_id] > MAX_ACTOR_DISTANCE:
            continue
        originals = []
        for other_id in same_locations[locations[event_id]]:
            other = events_by_id[other_id]
            time_difference = abs(_get_event_seconds(other) - _get_event_seconds(event))
            copy_type = _get_copy_type(frames[event_id], frames[other_id])
            if (
                other.team_id != event.team_id
                and distances[other_id] <= MAX_ACTOR_DISTANCE
                and other.period_id == event.period_id
                and time_difference <= MAX_COPY_TIME_DIFFERENCE
                and copy_type is not None
            ):
                originals.append((time_difference, other, copy_type))
        if len(originals) == 0:
            continue

        min_time_difference = min(original[0] for original in originals)
        nearest = [
            (other, copy_type)
            for time_difference, other, copy_type in originals
            if time_difference == min_time_difference
        ]
        actors = {
            other.player_id if copy_type == "swapped" else event.player_id
            for other, copy_type in nearest
        }
        if len(actors) > 1:
            continue

        original, copy_type = nearest[0]
        if copy_type == "swapped":
            owners[event_id] = (original, False)
            n_swapped += 1
        else:
            owners[event_id] = (event, True)
            n_mirrored += 1

    if n_mirrored + n_swapped > 0:
        LOGGER.info(
            f"Corrected {n_mirrored + n_swapped} freeze frames that were a copy of "
            f"the frame of an opponent's event: {n_mirrored} were mirrored, and "
            f"{n_swapped} were mirrored and given to the opponent's event."
        )
    return owners


def _get_event_seconds(event: tuple) -> float:
    """Function to get the time of an event in seconds since the start of the game,
    based on the minutes and seconds of the event.

    Args:
        event (tuple): the event, a row of the event data

    Returns:
        float: the time of the event in seconds
    """
    return event.minutes * 60 + event.seconds


def _get_copy_type(frame: dict, original_frame: dict) -> str | None:
    """Function to get how a 360 frame is a copy of the frame of an opponent's event
    with exactly the same locations, based on the flags of the players.

    Args:
        frame (dict): the 360 frame that may be a copy
        original_frame (dict): the 360 frame of the opponent's event

    Returns:
        str | None: "mirrored" when the ``teammate`` flags are the inverse of those
            in the original frame, "swapped" when the ``teammate`` and ``actor``
            flags are the same, and None otherwise.
    """
    players = frame["freeze_frame"]
    original_players = original_frame["freeze_frame"]
    if all(
        player["teammate"] != original["teammate"]
        for player, original in zip(players, original_players)
    ):
        return "mirrored"
    if all(
        player["teammate"] == original["teammate"]
        and player["actor"] == original["actor"]
        for player, original in zip(players, original_players)
    ):
        return "swapped"
    return None


def _get_frame_locations(frame: dict) -> tuple:
    """Function to get the locations of all players in a 360 frame, in the order of
    the 360 file, to find frames with exactly the same locations.

    Args:
        frame (dict): the 360 frame

    Returns:
        tuple: the (x, y) location of every player in the frame
    """
    return tuple(tuple(player["location"]) for player in frame["freeze_frame"])


def _get_keeper_columns(
    keeper_spells: list[tuple], team_ids: dict, event_time: tuple
) -> dict[str, str | None]:
    """Function to get the column id of the goalkeeper of both teams at the moment of
    an event.

    Args:
        keeper_spells (list[tuple]): the goalkeeper spells, see _get_keeper_spells()
        team_ids (dict): the team id of the home and the away team
        event_time (tuple): the period and the seconds in the period of the event

    Returns:
        dict[str, str | None]: the column id of the keeper of the home and the away
            team, None if no goalkeeper is found in the lineup.
    """
    return {
        side: next(
            (
                f"{side}_{jersey}"
                for spell_team_id, jersey, start, end in keeper_spells
                if spell_team_id == team_ids[side] and start <= event_time < end
            ),
            None,
        )
        for side in ["home", "away"]
    }


def _get_column_ids(
    players: list[dict],
    sides: list[str],
    actor_column: str | None,
    keeper_columns: dict[str, str | None],
) -> list[str | None]:
    """Function to get the column id of the identified players in a 360 frame. The
    actor gets its column id first, so an actor that is also a keeper keeps the
    column id of the actor. A keeper only gets a column id when exactly one player of
    that team is flagged as keeper and that player is not the actor; with more than
    one flagged keeper it is unknown who is who.

    Args:
        players (list[dict]): the players of the 360 frame
        sides (list[str]): the side ("home" or "away") of every player
        actor_column (str | None): the column id of the actor, None if unknown
        keeper_columns (dict[str, str | None]): the column id of the keeper of both
            sides, see _get_keeper_columns()

    Returns:
        list[str | None]: the column id of every player, None for anonymous players
    """
    column_ids = [None] * len(players)
    actors = [i for i, player in enumerate(players) if player["actor"]]
    if actor_column is not None and len(actors) == 1:
        column_ids[actors[0]] = actor_column

    for side, keeper_column in keeper_columns.items():
        keepers = [
            i
            for i, player in enumerate(players)
            if player["keeper"] and not player["actor"] and sides[i] == side
        ]
        if keeper_column not in (None, actor_column) and len(keepers) == 1:
            column_ids[keepers[0]] = keeper_column
    return column_ids


def _get_freeze_frame_row(
    frame: dict,
    ball_location: tuple[float, float],
    teammate_side: str,
    is_mirrored: bool,
    actor_column: str | None,
    keeper_columns: dict[str, str | None],
    pitch_dimensions: tuple,
) -> tuple[dict, bool]:
    """Function to create the row of an event in the freeze frame data.

    Args:
        frame (dict): the 360 frame of the event
        ball_location (tuple[float, float]): the start location of the event
        teammate_side (str): the side ("home" or "away") of the players with the
            ``teammate`` flag
        is_mirrored (bool): whether the locations are seen from the opponent of the
            teammates instead of from the teammates
        actor_column (str | None): the column id of the actor, None if unknown
        keeper_columns (dict[str, str | None]): the column id of the keeper of both
            sides, see _get_keeper_columns()
        pitch_dimensions (tuple): the length and width of the pitch in meters

    Returns:
        tuple[dict, bool]: the row with the locations by column, and whether players
            were left out because a team has more than N_ANONYMOUS_PLAYERS
            anonymous players.
    """
    other_side = "away" if teammate_side == "home" else "home"
    view_is_home = (teammate_side == "home") != is_mirrored
    players = frame["freeze_frame"]
    sides = [teammate_side if player["teammate"] else other_side for player in players]
    locations = _three_sixty_locations_to_meters(
        np.array([player["location"] for player in players], dtype=float).reshape(-1, 2),
        pitch_dimensions,
        view_is_home,
    )
    column_ids = _get_column_ids(players, sides, actor_column, keeper_columns)

    ball_x, ball_y = ball_location
    row = {"ball_x": ball_x, "ball_y": ball_y}
    anonymous = {"home": [], "away": []}
    for side, column_id, location in zip(sides, column_ids, locations):
        if column_id is None:
            anonymous[side].append(location)
        else:
            row[f"{column_id}_x"], row[f"{column_id}_y"] = location

    has_too_many_players = False
    for side, side_locations in anonymous.items():
        has_too_many_players |= len(side_locations) > N_ANONYMOUS_PLAYERS
        side_locations = np.array(side_locations).reshape(-1, 2)
        # without a ball location all distances are NaN and the stable sort keeps
        # the order of the 360 file
        distances = np.hypot(
            side_locations[:, 0] - ball_x, side_locations[:, 1] - ball_y
        )
        order = np.argsort(distances, kind="stable")[:N_ANONYMOUS_PLAYERS]
        for slot, idx in enumerate(order, start=1):
            row[f"{side}_u{slot}_x"], row[f"{side}_u{slot}_y"] = side_locations[idx]

    visible_area = np.array(frame.get("visible_area", []), dtype=float)
    row["visible_area"] = _three_sixty_locations_to_meters(
        visible_area.reshape(-1, 2), pitch_dimensions, view_is_home
    ).tolist()
    return row, has_too_many_players


def _get_freeze_frame_columns(rows: dict) -> list[str]:
    """Function to get the location columns of the freeze frame data: the ball, then
    per team the identified players by jersey number and the anonymous players.

    Args:
        rows (dict): the rows of the freeze frame data by event_id

    Returns:
        list[str]: the location columns
    """
    columns = ["ball_x", "ball_y"]
    for side in ["home", "away"]:
        jerseys = sorted(
            {
                int(column.split("_")[1])
                for row in rows.values()
                for column in row
                if column.startswith(f"{side}_") and column.split("_")[1].isdigit()
            }
        )
        for column_id in [f"{side}_{jersey}" for jersey in jerseys] + [
            f"{side}_u{slot}" for slot in range(1, N_ANONYMOUS_PLAYERS + 1)
        ]:
            columns.extend([f"{column_id}_x", f"{column_id}_y"])
    return columns


def _check_input_values(loc: str, str_type: str) -> None:
    """Function to check the input values for load_statsbomb_event_data

    Args:
        loc (str): location of the file,
        str_type (str): type of file, should be one of: events_loc, match_loc,
            lineup_loc or three_sixty_loc

    Returns:
        None
    """
    if not isinstance(loc, str):
        LOGGER.error(f"{str_type} should be a string, not a {type(loc)}")
        raise TypeError(f"{str_type} should be a string, not a {type(loc)}")

    elif not loc[-5:] == ".json":
        LOGGER.error(f"{str_type} should by of .json format, not {loc.split('.')[-1]}")
        raise ValueError(
            f"{str_type} should by of .json format, not {loc.split('.')[-1]}"
        )

    elif not os.path.exists(loc):
        LOGGER.error(f"File {loc} does not exist.")
        raise FileNotFoundError(f"File {loc} does not exist.")


def _load_metadata(match_loc: str, lineup_loc: str, pitch_dimensions: tuple) -> Metadata:
    """Function to load metadata from the match.json and lineup.json files

    Args:
        match_loc (str): location of the match.json file
        lineup_loc (str): location of the lineup.json file
        pitch_dimensions (tuple): the length and width of the pitch in meters

    Returns:
        MetaData: all metadata information of the current game
    """
    with open(match_loc, "r", encoding="utf-8") as f:
        match_json = json.load(f)[0]

    lineup_json, renumbered_players = _load_lineups(lineup_loc)
    if len(renumbered_players) > 0:
        message = (
            "Some players have the same shirt number as a teammate, they got an unused "
            f"shirt number instead: {', '.join(renumbered_players)}."
        )
        LOGGER.warning(message)
        warnings.warn(message=message, category=DataBallPyWarning)

    home_index = (
        0 if lineup_json[0]["team_id"] == match_json["home_team"]["home_team_id"] else 1
    )
    away_index = 1 if home_index == 0 else 0

    home_players = _get_player_info(lineup_json[home_index]["lineup"])
    away_players = _get_player_info(lineup_json[away_index]["lineup"])

    kick_off = match_json["kick_off"]
    if kick_off is None:
        message = "The kick-off time of the game is unknown, 00:00 is used instead."
        LOGGER.warning(message)
        warnings.warn(message=message, category=DataBallPyWarning)
        kick_off = "00:00"
    game_start = pd.to_datetime(match_json["match_date"] + " " + kick_off, utc=True)
    periods = {
        "period_id": [1, 2, 3, 4, 5],
        "start_datetime_ed": [
            game_start,
            game_start + pd.to_timedelta(60, unit="minutes"),
            pd.NaT,
            pd.NaT,
            pd.NaT,
        ],
        "end_datetime_ed": [
            game_start + pd.to_timedelta(45, unit="minutes"),
            game_start + pd.to_timedelta(105, unit="minutes"),
            pd.NaT,
            pd.NaT,
            pd.NaT,
        ],
    }

    metadata = Metadata(
        game_id=match_json["match_id"],
        pitch_dimensions=pitch_dimensions,
        periods_frames=pd.DataFrame(periods),
        frame_rate=MISSING_INT,
        home_team_id=match_json["home_team"]["home_team_id"],
        home_team_name=match_json["home_team"]["home_team_name"],
        home_players=home_players,
        home_score=match_json["home_score"],
        home_formation="",
        away_team_id=match_json["away_team"]["away_team_id"],
        away_team_name=match_json["away_team"]["away_team_name"],
        away_players=away_players,
        away_score=match_json["away_score"],
        away_formation="",
        country=match_json["competition"]["country_name"],
    )
    return metadata


def _load_lineups(lineup_loc: str) -> tuple[list, list[str]]:
    """Function to load the lineup.json file and make sure that all players of a team
    have a unique shirt number. When players of a team have the same shirt number,
    the first one that played keeps it, and the others get the lowest unused number.

    Args:
        lineup_loc (str): location of the lineup.json file

    Returns:
        tuple[list, list[str]]: the content of the lineup.json file, and the players
            that got another shirt number, as "name (number)".
    """
    with open(lineup_loc, "r", encoding="utf-8") as f:
        lineup_json = json.load(f)

    renumbered_players = []
    for team in lineup_json:
        used_numbers = {player["jersey_number"] for player in team["lineup"]}
        unused_numbers = (i for i in range(1, 101) if i not in used_numbers)
        taken_numbers = set()
        # players with a position played in the game
        for player in sorted(team["lineup"], key=lambda x: len(x["positions"]) == 0):
            if player["jersey_number"] in taken_numbers:
                player["jersey_number"] = next(unused_numbers)
                renumbered_players.append(
                    f"{player['player_name']} ({player['jersey_number']})"
                )
            taken_numbers.add(player["jersey_number"])
    return lineup_json, renumbered_players


def _get_player_info(players_data: list) -> pd.DataFrame:
    """Function to loop over all players and save data in a pd.DataFrame

    Args:
        players_data (list): for every player a dictionary with info about the player

    Returns:
        pd.DataFrame: all information of the players
    """

    n = len(players_data)
    result_dict = {
        "id": [MISSING_INT] * n,
        "full_name": [""] * n,
        "formation_place": [MISSING_INT] * n,
        "position": ["unspecified"] * n,
        "starter": [False] * n,
        "shirt_num": [MISSING_INT] * n,
    }

    positions = {
        "goalkeeper": [1],
        "defender": [2, 3, 4, 5, 6, 7, 8, 9],
        "midfielder": [10, 11, 12, 13, 14, 15, 16, 18, 19, 20],
        "forward": [17, 21, 22, 23, 24, 25],
    }
    position_id_map = {i: position for position, ids in positions.items() for i in ids}

    for id, player in enumerate(players_data):
        if len(player["positions"]) > 0:
            if player["positions"][0]["from"] == "00:00":
                result_dict["starter"][id] = True
            result_dict["formation_place"][id] = player["positions"][0]["position_id"]
            result_dict["position"][id] = position_id_map[
                player["positions"][0]["position_id"]
            ]

        result_dict["id"][id] = player["player_id"]
        result_dict["full_name"][id] = player["player_name"]
        result_dict["shirt_num"][id] = player["jersey_number"]

    return pd.DataFrame(result_dict)


def _load_event_data(
    events_loc: str, metadata: Metadata, pitch_dimensions: tuple
) -> tuple[pd.DataFrame, dict, Metadata]:
    """This function retrieves the event data of a specific game. The x
    and y coordinates provided have been scaled to the dimensions of the pitch, with
    (0, 0) being the center. Additionally, the coordinates have been standardized so
    that the home team is represented as playing from left to right for the entire
    game, and the away team is represented as playing from right to left.

    Args:
        events_loc (str): location of the events.json file
        metadata (Metadata): metadata of the game
        pitch_dimensions (tuple): the length and with of the pitch in meters.

    Returns:
        Tuple[pd.DataFrame, dict, Metadata]: the event data of the game, the
            extra information of the shot, pass and dribble events, and the updated
            metadata
    """
    with open(events_loc, "r", encoding="utf-8") as f:
        events_json = json.load(f)

    formations = {
        event["team"]["id"]: str(event["tactics"]["formation"])
        for event in events_json
        if event["type"]["id"] == 35
    }
    metadata.home_formation = formations[metadata.home_team_id]
    metadata.away_formation = formations[metadata.away_team_id]

    events_to_exclude = {
        5: "Camera On",
        18: "Half Start",
        19: "Substitution",
        26: "Player On",
        27: "Player Off",
        34: "Half End",
        35: "formations",
        36: "Tactical Shift",
    }

    events_json = [
        event
        for event in events_json
        if event["type"]["id"] not in events_to_exclude.keys()
    ]
    # passes that intercept the ball get an extra interception row before the pass,
    # like socceraction does for SPADL
    rows = []
    for event in events_json:
        if event.get("pass", {}).get("type", {}).get("name") == "Interception":
            rows.append((event, True))
        rows.append((event, False))
    n = len(rows)
    xy_cell_offset, shot_cell_offset = _get_cell_offsets(events_json)

    event_data = {
        "event_id": list(range(0, n)),
        "databallpy_event": [None] * n,
        "period_id": [MISSING_INT] * n,
        "minutes": [MISSING_INT] * n,
        "seconds": [np.nan] * n,
        "player_id": [MISSING_INT] * n,
        "player_name": [None] * n,
        "team_id": [MISSING_INT] * n,
        "is_successful": [None] * n,
        "start_x": [np.nan] * n,
        "start_y": [np.nan] * n,
        "end_x": [np.nan] * n,
        "end_y": [np.nan] * n,
        "datetime": [pd.NaT] * n,
        "original_event": [None] * n,
        "original_event_id": [None] * n,
        "original_outcome": [None] * n,
        "team_name": [None] * n,
        "action_type": [None] * n,
        "action_result": [None] * n,
        "action_bodypart": [None] * n,
    }

    databallpy_mapping = {
        "Pass": "pass",
        "Shot": "shot",
        "Dribble": "dribble",
    }

    shot_events = {}
    pass_events = {}
    dribble_events = {}

    x_multiplier = pitch_dimensions[0] / 120.0
    y_multiplier = pitch_dimensions[1] / 80.0

    for id, (event, is_interception) in enumerate(rows):
        cell_offset = (
            shot_cell_offset if event["type"]["name"] == "Shot" else xy_cell_offset
        )
        event_data["event_id"][id] = id
        event_data["original_event_id"][id] = event["id"]
        event_data["period_id"][id] = event.get("period", MISSING_INT)
        event_data["minutes"][id] = event.get("minute", MISSING_INT)
        event_data["seconds"][id] = _get_seconds(event)
        event_data["player_id"][id] = (
            event["player"]["id"] if "player" in event.keys() else MISSING_INT
        )
        event_data["team_id"][id] = (
            event["team"]["id"] if "team" in event.keys() else MISSING_INT
        )
        if "location" in event.keys():
            event_data["start_x"][id], event_data["start_y"][id] = _location_to_meters(
                event["location"],
                cell_offset,
                pitch_dimensions,
                x_multiplier,
                y_multiplier,
            )
        minutes_in_period = event["minute"] - PERIOD_START_MINUTES[event["period"]]
        event_data["datetime"][id] = pd.to_datetime(
            metadata.periods_frames["start_datetime_ed"][event["period"] - 1]
            + pd.to_timedelta(
                minutes_in_period * 60 + event_data["seconds"][id], unit="seconds"
            )
        )
        event_data["original_event"][id] = event["type"]["name"].lower().replace("*", "")
        event_data["player_name"][id] = (
            event["player"]["name"] if "player" in event.keys() else None
        )
        event_data["team_name"][id] = (
            event["team"]["name"] if "team" in event.keys() else None
        )

        if is_interception:
            event_data["original_event"][id] = "interception"
            event_data["action_type"][id] = "interception"
            event_data["action_result"][id] = "success"
            event_data["action_bodypart"][id] = "foot"
            continue

        action_type, action_result, action_bodypart = _get_statsbomb_spadl_action(event)
        event_data["action_type"][id] = action_type
        event_data["action_result"][id] = action_result
        event_data["action_bodypart"][id] = action_bodypart
        if action_result == "owngoal":
            # the own goal ends in the own goal of the team, which plays left to right
            event_data["end_x"][id] = -pitch_dimensions[0] / 2
            event_data["end_y"][id] = 0.0
        else:
            for key in ["pass", "shot", "carry"]:
                if "end_location" in event.get(key, {}):
                    event_data["end_x"][id], event_data["end_y"][id] = (
                        _location_to_meters(
                            event[key]["end_location"],
                            cell_offset,
                            pitch_dimensions,
                            x_multiplier,
                            y_multiplier,
                        )
                    )

        event_type_object = (
            event["type"]["name"]
            .lower()
            .replace(" ", "_")
            .replace("*", "")
            .replace("-", "_")
            .replace("/", "-")
        )

        if event["type"]["name"] in databallpy_mapping:
            databallpy_event = databallpy_mapping[event["type"]["name"]]
            event_data["databallpy_event"][id] = databallpy_event
            if databallpy_event == "shot":
                shot_events[id] = _get_shot_event(event)
                event_data["is_successful"][id] = (
                    event[event_type_object]["outcome"]["name"] == "Goal"
                )

            elif databallpy_event == "pass":
                pass_events[id] = _get_pass_event(event)
                event_data["is_successful"][id] = (
                    event[event_type_object].get("outcome") is None
                )
            elif databallpy_event == "dribble":
                dribble_events[id] = _get_dribble_event(event)
                event_data["is_successful"][id] = (
                    event[event_type_object]["outcome"]["name"] == "Complete"
                )

        if event_type_object in event.keys():
            if "outcome" in event[event_type_object]:
                event_data["original_outcome"][id] = event[event_type_object]["outcome"][
                    "name"
                ]

    event_data = pd.DataFrame(event_data)
    event_data["is_successful"] = event_data["is_successful"].astype("boolean")

    event_data.loc[
        event_data["team_id"] == metadata.away_team_id, ["start_x", "end_x"]
    ] *= -1
    event_data.loc[
        event_data["team_id"] == metadata.home_team_id, ["start_y", "end_y"]
    ] *= -1
    event_data = _add_spadl_columns(event_data)

    return (
        event_data,
        create_all_event_extras(
            {
                "shot_events": shot_events,
                "pass_events": pass_events,
                "dribble_events": dribble_events,
            }
        ),
        metadata,
    )


def _get_shot_event(event: dict) -> dict:
    """This function retrieves the extra information of a shot event.

    Args:
        event (dict): the shot event.

    Returns:
        dict: the extra information of the shot event
    """

    shot_outcome_mapping = {
        "Blocked": "blocked",
        "Goal": "goal",
        "Off T": "miss_off_target",
        "Post": "miss_hit_post",
        "Saved": "miss",
        "Wayward": "miss",
        "Saved Off Target": "miss",
        "Saved to Post": "miss_hit_post",
    }

    return {
        "related_event_id": event["related_events"],
        "outcome": event["shot"]["outcome"]["name"] == "Goal",
        "body_part": BODY_PART_MAPPING[event["shot"]["body_part"]["name"]],
        "possession_type": POSSESSION_TYPE_MAPPING[event["shot"]["type"]["name"]],
        "set_piece": SET_PIECE_TYPE_MAPPING[event["shot"]["type"]["name"]],
        "outcome_str": shot_outcome_mapping[event["shot"]["outcome"]["name"]],
    }


def _get_pass_event(event: dict) -> dict:
    """This function retrieves the extra information of a pass event.

    Args:
        event (dict): the pass event.

    Returns:
        dict: the extra information of the pass event
    """

    pass_type_mapping = {
        "Inswinging": "unspecified",
        "Outswinging": "unspecified",
        "Straight": "unspecified",
        "Through Ball": "through_ball",
    }

    pass_type = "unspecified"
    possession_type = "unspecified"
    set_piece = "unspecified"
    body_part = "unspecified"
    receiver_player_id = MISSING_INT
    related_events = None

    if "technique" in event["pass"].keys():
        pass_type = pass_type_mapping[event["pass"]["technique"]["name"]]

    if "type" in event["pass"].keys():
        possession_type = POSSESSION_TYPE_MAPPING[event["pass"]["type"]["name"]]
        set_piece = SET_PIECE_TYPE_MAPPING[event["pass"]["type"]["name"]]

    if "body_part" in event["pass"].keys():
        body_part = BODY_PART_MAPPING[event["pass"]["body_part"]["name"]]

    if "recipient" in event["pass"].keys():
        receiver_player_id = event["pass"]["recipient"]["id"]

    if "related_events" in event.keys():
        related_events = event["related_events"]

    return {
        "related_event_id": related_events,
        "outcome": False if "goal-assist" not in event["pass"].keys() else True,
        "body_part": body_part,
        "possession_type": possession_type,
        "set_piece": set_piece,
        "receiver_player_id": receiver_player_id,
        "outcome_str": "unspecified",
        "pass_type": pass_type,
    }


def _get_dribble_event(event: dict) -> dict:
    """This function retrieves the extra information of a dribble event.

    Args:
        event (dict): the dribble event.

    Returns:
        dict: the extra information of the dribble event
    """
    related_events = None
    if "related_events" in event.keys():
        related_events = event["related_events"]

    return {
        "related_event_id": related_events,
        "outcome": event["dribble"]["outcome"]["name"] == "Complete",
        "body_part": "unspecified",
        "possession_type": "unspecified",
        "set_piece": "unspecified",
        "duel_type": "unspecified",
        "with_opponent": None,
    }


def _get_seconds(event: dict) -> float:
    """Function to get the seconds of an event, including the milliseconds of the
    timestamp of the event.

    Args:
        event (dict): statsbomb event

    Returns:
        float: the seconds of the event, np.nan if they are missing
    """
    if "second" not in event:
        return np.nan
    timestamp = event.get("timestamp", "")
    milliseconds = float("0." + timestamp.split(".")[1]) if "." in timestamp else 0.0
    return event["second"] + milliseconds


def _get_cell_offsets(events: list[dict]) -> tuple[float, float]:
    """Function to get the offset to the center of the statsbomb cells. Statsbomb
    locations are cell based, with cells of 1 yard (fidelity version 1) or 0.1 yard
    (fidelity version 2). Like socceraction, the fidelity version is inferred from
    the data, separately for shots and for the other events.

    Args:
        events (list[dict]): the statsbomb events

    Returns:
        tuple[float, float]: half the cell size in yards of the events that are not
            shots and of the shots.
    """

    def is_high_fidelity(is_shot: bool) -> bool:
        return any(
            value % 1 != 0
            for event in events
            if (event["type"]["name"] == "Shot") == is_shot and "location" in event
            for value in event["location"]
        )

    xy_cell_offset = 0.05 if is_high_fidelity(False) else 0.5
    shot_cell_offset = 0.05 if is_high_fidelity(True) else xy_cell_offset
    return xy_cell_offset, shot_cell_offset


def _location_to_meters(
    location: list,
    cell_offset: float,
    pitch_dimensions: tuple,
    x_multiplier: float,
    y_multiplier: float,
) -> tuple[float, float]:
    """Function to convert a statsbomb location to meters with (0, 0) being the center
    of the pitch. The y and z of 3D shot end locations are always detailed to a tenth
    of a yard.

    Args:
        location (list): the statsbomb location, [x, y] or [x, y, z] in yards
        cell_offset (float): half the size of a statsbomb cell in yards.
        pitch_dimensions (tuple): pitch dimensions in x and y direction.
        x_multiplier (float): The value to multiply the x locations with to get to
            meters. E.g. 105/120 = 0.875.
        y_multiplier (float): The value to multiply the y locations with to get to
            meters. E.g. 68/80 = 0.85.

    Returns:
        tuple[float, float]: the x and y location in meters
    """
    y_cell_offset = 0.05 if len(location) == 3 else cell_offset
    return (
        (location[0] - cell_offset) * x_multiplier - pitch_dimensions[0] / 2,
        (location[1] - y_cell_offset) * y_multiplier - pitch_dimensions[1] / 2,
    )


def _get_spadl_bodypart(event_object: dict, default: str) -> str:
    """Function to map the statsbomb body part to the SPADL vocabulary.

    Args:
        event_object (dict): the event specific information, e.g. event["pass"]
        default (str): the SPADL body part when no body part is given

    Returns:
        str: the SPADL body part
    """
    body_part = event_object.get("body_part", {}).get("name")
    if body_part is None:
        return default
    if "Head" in body_part:
        return "head"
    if body_part == "Left Foot":
        return "foot_left"
    if body_part == "Right Foot":
        return "foot_right"
    if "Foot" in body_part or body_part == "Drop Kick":
        return "foot"
    return "other"


def _get_statsbomb_spadl_action(
    event: dict,
) -> tuple[str | None, str | None, str | None]:
    """Function to map a statsbomb event to the SPADL vocabulary. Follows the
    socceraction conversion of statsbomb data, but also maps all keeper save types to
    keeper saves, second yellow cards to red cards and keeper sweeper clearances to
    clearances.

    Args:
        event (dict): the statsbomb event

    Returns:
        tuple[str | None, str | None, str | None]: The SPADL action type, result and
            bodypart, all None for events that are not SPADL actions
    """
    event_name = event["type"]["name"]

    if event_name == "Pass":
        pass_info = event["pass"]
        pass_type = pass_info.get("type", {}).get("name")
        is_crossed = pass_info.get("height", {}).get(
            "name"
        ) == "High Pass" or pass_info.get("cross", False)
        bodypart = _get_spadl_bodypart(pass_info, "foot")
        if pass_type == "Free Kick":
            action_type = "freekick_crossed" if is_crossed else "freekick_short"
        elif pass_type == "Corner":
            action_type = "corner_crossed" if is_crossed else "corner_short"
        elif pass_type == "Goal Kick":
            action_type = "goalkick"
        elif pass_type == "Throw-in":
            action_type = "throw_in"
            bodypart = _get_spadl_bodypart(pass_info, "other")
        elif pass_info.get("cross", False):
            action_type = "cross"
        else:
            action_type = "pass"

        outcome = pass_info.get("outcome", {}).get("name")
        if outcome in ["Injury Clearance", "Unknown"]:
            # passes that are not part of the play
            return None, None, None
        if outcome in ["Incomplete", "Out"]:
            result = "fail"
        elif outcome == "Pass Offside":
            result = "offside"
        else:
            result = "success"
        return action_type, result, bodypart

    if event_name == "Shot":
        shot_info = event["shot"]
        shot_type = shot_info.get("type", {}).get("name")
        if shot_type == "Free Kick":
            action_type = "shot_freekick"
        elif shot_type == "Penalty":
            action_type = "shot_penalty"
        else:
            action_type = "shot"
        result = (
            "success" if shot_info.get("outcome", {}).get("name") == "Goal" else "fail"
        )
        return action_type, result, _get_spadl_bodypart(shot_info, "foot")

    if event_name == "Goal Keeper":
        keeper_info = event["goalkeeper"]
        keeper_type = keeper_info.get("type", {}).get("name")
        outcome = keeper_info.get("outcome", {}).get("name")
        if keeper_type in SPADL_KEEPER_SAVES:
            action_type = "keeper_save"
        elif keeper_type == "Keeper Sweeper" and outcome == "Clear":
            action_type = "clearance"
        elif keeper_type in ["Collected", "Keeper Sweeper"]:
            action_type = "keeper_claim"
        elif keeper_type == "Punch":
            action_type = "keeper_punch"
        else:
            return None, None, None
        result = "fail" if outcome in ["In Play Danger", "No Touch"] else "success"
        return action_type, result, _get_spadl_bodypart(keeper_info, "other")

    if event_name == "Foul Committed":
        card = event.get("foul_committed", {}).get("card", {}).get("name", "")
        if card == "Second Yellow" or "Red" in card:
            result = "red_card"
        elif "Yellow" in card:
            result = "yellow_card"
        else:
            result = "fail"
        return "foul", result, "foot"

    if event_name == "Duel":
        if event["duel"].get("type", {}).get("name") != "Tackle":
            return None, None, None
        outcome = event["duel"].get("outcome", {}).get("name")
        result = "fail" if outcome in ["Lost In Play", "Lost Out"] else "success"
        return "tackle", result, "foot"

    if event_name == "Interception":
        outcome = event.get("interception", {}).get("outcome", {}).get("name")
        result = "fail" if outcome in ["Lost In Play", "Lost Out"] else "success"
        return "interception", result, "foot"

    if event_name == "Dribble":
        outcome = event["dribble"].get("outcome", {}).get("name")
        return "take_on", "fail" if outcome == "Incomplete" else "success", "foot"

    if event_name == "Clearance":
        return (
            "clearance",
            "success",
            _get_spadl_bodypart(event.get("clearance", {}), "foot"),
        )

    if event_name == "Carry":
        return "dribble", "success", "foot"

    if event_name == "Own Goal Against":
        # statsbomb does not give the body part of own goals
        return "bad_touch", "owngoal", "other"

    if event_name == "Miscontrol":
        return "bad_touch", "fail", "foot"

    return None, None, None
